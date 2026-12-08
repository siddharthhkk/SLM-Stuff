#include <unistd.h>

#include <cstdlib>
#include <ctime>
#include <iostream>
#include <string>
#include <vector>

#include "llmc/dataloader.h"
#include "llmc/tokenizer.h"
#include "tinytorch.hpp"

using namespace tinytorch;
using namespace std;

struct GPT2Config{
    int max_context_length;      // context length or sequence length for training or block_size
    int vocab_size;
    int padding_vocab_size;  // padding vocab size for efficient attention to avoid memory fragmentation, like vocab_size = 50257, padding_vocab_size = 50304
    int num_layers;
    int num_heads;
    int hidden_size;         // embedding num
};

struct Block{
    Tensor *ln_1_weight;        // layer norm weights (hidden_size)
    Tensor *ln_1_bias;          // layer norm bias (hidden_size)
    Tensor *attn_qkv_weight;    // attention query, key, value weights (3 * hidden_size, hidden_size)
    Tensor *attn_qkv_bias;      // attention query, key, value bias (3 * hidden_size)
    Tensor *attn_out_weight;    // attention projection weights (hidden_size, hidden_size)
    Tensor *attn_out_bias;      // attention projection bias (hidden_size)
    Tensor *ln_2_weight;        
    Tensor *ln_2_bias;          
    Tensor *ffn_weight;         // ffn weights (4 * hidden_size, hidden_size)
    Tensor *ffn_bias;           // ffn bias (4 * hidden_size)
    Tensor *ffn_out_weight;     // ffn projection weights (hidden_size, hidden_size)
    Tensor *ffn_out_bias;       // ffn projection bias (hidden_size)      
};

struct Embedding{
    Tensor *word_embedding;      // word embedding weights (vocab_size, hidden_size)
    Tensor *position_embedding;  // position embedding weights (block_size, hidden_size)
};

struct LMhead{
    Tensor *lnf_weight;        // layer norm weights (hidden_size)
    Tensor *lnf_bias;          // layer norm bias (hidden_size)
};

struct GPT2{
    GPT2Config config;
    TensorContext *ctx{nullptr};   // tensor memory context for the model
    struct Embedding embedding;
    vector<struct Block> blocks;
    struct LMhead lm_head;
    vector<Tensor *> params;  // all parameters in the model, for optimizer
    int num_parameters;            // total number of parameters in the model

    int batch_size;
    int context_length;   // context length or sequence length for training

    Tensor *input{nullptr};  // input token (B, T)
    Tensor *input_pos{nullptr};  // input position (B, T)
    Tensor *target{nullptr}; // target token (B, T)

    Tensor *logits{nullptr}; // logits (B, T, padding_vocab_size)
    Tensor *probs{nullptr};  // probs (B, T, padding_vocab_size)
    Tensor *loss{nullptr};   // loss (B, T)
    float mean_loss;

    vector<float> m_memory;
    vector<float> v_memory;
};

void gpt2_build_from_checkpoint(GPT2 *model, const string &checkpoint_path){
    FILE *model_file = fopen(checkpoint_path.c_str(), "rb");
    if(model_file == nullptr){
        throw runtime_error("Could not open checkpoint file: " + checkpoint_path);
    }

    int model_header[256];
    fread(model_header, sizeof(int), 256, model_file);   // write model_file header to model_header
    if (model_header[0] != 20240326){
        throw runtime_error("Bad magic number in model checkpoint file: " + checkpoint_path);
    }
    if (model_header[1] != 3){
        throw runtime_error("Bad version number in model checkpoint file:" + checkpoint_path);
    }

    // read the hyperparameters from the model header
    int maxT, V, Vp, L, NH, C;
    model->config.max_context_length = maxT = model_header[2];
    model->config.vocab_size = V = model_header[3];
    model->config.num_layers = L = model_header[4];
    model->config.num_heads = NH = model_header[5];
    model->config.hidden_size = C = model_header[6];
    model->config.padding_vocab_size = Vp = model_header[7];

    // print the hyperparameters
    cout << "GPT2 model hyperparameters:" << endl;
    cout << "  max_context_length: " << maxT << endl;
    cout << "  vocab_size: " << V << endl;
    cout << "  padding_vocab_size: " << Vp << endl;
    cout << "  num_layers: " << L << endl;
    cout << "  num_heads: " << NH << endl;
    cout << "  hidden_size: " << C << endl;

    // initialize the model tensors
    assert(model->ctx == nullptr);
    TensorContext *ctx;
    model->ctx = ctx = new TensorContext((size_t) 8 * 1024 * 1024 * 1024);  // 8 * 1GB

    model->embedding.word_embedding = ctx->NewTensor({Vp, C});
    model->embedding.position_embedding = ctx->NewTensor({maxT, C});
    model->params.insert(model->params.end(), {model->embedding.word_embedding, model->embedding.position_embedding});

    vector<vector<Tensor *>> block_params;
    for(int i = 0; i < L; i++){
        auto &blocks = model->blocks;
        blocks.emplace_back(Block{.ln_1_weight = ctx->NewTensor({C}),
                              .ln_1_bias = ctx->NewTensor({C}),
                              .attn_qkv_weight = ctx->NewTensor({3 * C, C}),
                              .attn_qkv_bias = ctx->NewTensor({3 * C}),
                              .attn_out_weight = ctx->NewTensor({C, C}),
                              .attn_out_bias = ctx->NewTensor({C}),
                              .ln_2_weight = ctx->NewTensor({C}),
                              .ln_2_bias = ctx->NewTensor({C}),
                              .ffn_weight = ctx->NewTensor({4 * C, C}),
                              .ffn_bias = ctx->NewTensor({4 * C}),
                              .ffn_out_weight = ctx->NewTensor({C, 4 * C}),
                              .ffn_out_bias = ctx->NewTensor({C})});
        block_params.push_back({blocks[i].ln_1_weight, blocks[i].ln_1_bias,
                                blocks[i].attn_qkv_weight, blocks[i].attn_qkv_bias,
                                blocks[i].attn_out_weight, blocks[i].attn_out_bias,
                                blocks[i].ln_2_weight, blocks[i].ln_2_bias,
                                blocks[i].ffn_weight, blocks[i].ffn_bias,
                                blocks[i].ffn_out_weight, blocks[i].ffn_out_bias});
    };

    // the order of the parameters in the checkpoint file is one parameter for all layers, then the next parameter for all layers, etc.
    for(int i = 0; i < block_params[0].size(); i++){
        for(int l = 0; l < L; l++){
            model->params.push_back(block_params[l][i]);
        }
    }
    model->lm_head.lnf_weight = ctx->NewTensor({C});
    model->lm_head.lnf_bias = ctx->NewTensor({C});
    model->params.insert(model->params.end(), {model->lm_head.lnf_weight, model->lm_head.lnf_bias});

    // load the parameters
    model->num_parameters = 0;
    for(auto t : model->params){
        model->num_parameters += t->NumElements();
        fread(t->data(), sizeof(float), t->NumElements(), model_file);
    }
    fclose(model_file);
    
    cout << "Number of parameters: " << model->num_parameters << endl;
    ctx->PrintLayout();
    cout << "Checkpoint loaded successfully! " << checkpoint_path << endl;
}

void gpt2_save_checkpoint(const GPT2 *model, const string &checkpoint_path){
    if(model->params.empty() || model->num_parameters <= 0){
        throw runtime_error("Cannot save an uninitialized model.");
    }

    FILE *model_file = fopen(checkpoint_path.c_str(), "wb");
    if(model_file == nullptr){
        throw runtime_error("Could not open checkpoint file for writing: " + checkpoint_path);
    }

    int model_header[256] = {};
    model_header[0] = 20240326;
    model_header[1] = 3;
    model_header[2] = model->config.max_context_length;
    model_header[3] = model->config.vocab_size;
    model_header[4] = model->config.num_layers;
    model_header[5] = model->config.num_heads;
    model_header[6] = model->config.hidden_size;
    model_header[7] = model->config.padding_vocab_size;

    if(fwrite(model_header, sizeof(int), 256, model_file) != 256){
        fclose(model_file);
        throw runtime_error("Failed to write checkpoint header: " + checkpoint_path);
    }

    for(auto param : model->params){
        if(fwrite(param->data(), sizeof(float), param->NumElements(), model_file) !=
           param->NumElements()){
            fclose(model_file);
            throw runtime_error("Failed to write checkpoint parameters: " + checkpoint_path);
        }
    }

    if(fclose(model_file) != 0){
        throw runtime_error("Failed to close checkpoint file: " + checkpoint_path);
    }
    cout << "Checkpoint saved successfully! " << checkpoint_path << endl;
}

void forward(GPT2 *model, const int *inputs, const int *targets, int B, int T){
    if(model->num_parameters == 0){
        throw runtime_error("Model parameters are not initialized.");
    }
    int maxT, V, Vb, L, NH, C, HS;
    maxT = model->config.max_context_length;
    V = model->config.vocab_size;
    Vb = model->config.padding_vocab_size;
    L = model->config.num_layers;
    NH = model->config.num_heads;
    C = model->config.hidden_size;
    HS = C / NH;

    auto ctx = model->ctx;

    // first time forward, allocate the input and target tensors
    if(model->input == nullptr){
        model->batch_size = B;
        model->context_length = T;
        model->input = ctx->NewTensor({B, T}, kI32);
        
        vector<int> pos((size_t) B * T);
        for(int i = 0; i < B; i++){
            for(int j = 0; j < T; j++){
                pos[i * T + j] = j;
            }
        }
        model->input_pos = ctx->NewTensor({B, T}, kI32)->Fill(pos);
        model->target = ctx->NewTensor({B, T}, kI32);

        auto &encoded = (*model->embedding.word_embedding)[*model->input] + (*model->embedding.position_embedding)[*model->input_pos];
        auto *residual = &encoded;
        for(int i = 0; i < L; i++){
            auto &block = model->blocks[i];
            auto &ln_1 = residual->Norm() * *block.ln_1_weight + *block.ln_1_bias;   //(B, T, C)
            auto &qkv = ln_1.MatMul(*block.attn_qkv_weight) + *block.attn_qkv_bias;   //(B, T, 3 * C)
            const auto &qkv_split = qkv.Split(C, 2);   // split into 3 tensors along the last dimension

            // multi-head attention
            auto &q = qkv_split[0]->View({B, T, NH, HS}).Transpose(1, 2);  // (B, NH, T, HS)
            auto &k = qkv_split[1]->View({B, T, NH, HS}).Transpose(1, 2);
            auto &v = qkv_split[2]->View({B, T, NH, HS}).Transpose(1, 2);
            auto attn = &(q.MatMul(k) * (1.0f / sqrtf(HS))); // (B, NH, T, T)

            // masking out the future tokens!
            attn = &attn->Softmax(true);
            attn = &attn->MatMul(v.Transpose(2, 3));
            attn = &attn->Transpose(1, 2).View({B, T, C});   
            auto &attn_proj = attn->MatMul(*block.attn_out_weight) + *block.attn_out_bias;

            auto &residual_2 = *residual + attn_proj;
            auto &ln_2 = residual_2.Norm() * *block.ln_2_weight + *block.ln_2_bias;
            
            // feed-forward network
            auto &ffn = ln_2.MatMul(*block.ffn_weight) + *block.ffn_bias;            // (B, T, 4 * C)
            auto &gelu = ffn.Gelu();
            auto &ffn_proj = gelu.MatMul(*block.ffn_out_weight) + *block.ffn_out_bias;  // (B, T, C)
            auto &residual_3 = residual_2 + ffn_proj;
            residual = &residual_3;
        }
        auto &ln_f = residual->Norm() * *model->lm_head.lnf_weight + *model->lm_head.lnf_bias;   // (B, T, C)
        model->logits = &ln_f.MatMul(*model->embedding.word_embedding);                          // (B, T, Vb)
        model->probs = &model->logits->Softmax(false, V);
        model->loss = &model->probs->CrossEntropy(*model->target);
        ctx->PrintLayout();
        cout << "Computation Graph created successfully!" << endl;
    }

    else if(model->batch_size != B || model->context_length != T){
        if(targets != nullptr){
            throw runtime_error("Dynamic batch size or sequence length not supported");
        }
        else if(B > model->batch_size || T > model->context_length){
            throw runtime_error("Too large batch size or sequence length for the current model");
        }
    }

    model->input->Fill(inputs); 
    if(targets != nullptr){
        // fill the target tensor
        model->target->Fill(targets);
        model->loss->Forward();
        
        float mean_loss = 0.0f;
        for(int i = 0; i < B * T; i++){
            mean_loss += *((float *) model->loss->data() + i);
        }
        mean_loss /= B*T;
        model->mean_loss = mean_loss;
    }
    else{
        model->probs->Forward();
        model->mean_loss = -1.0f;
    }
}

void backward(GPT2 *model){
    float dloss_mean = 1.0f / (model->batch_size * model->context_length);
    model->loss->Backward(dloss_mean);
}

void zero_grad(GPT2 *model){
    model->loss->ZeroGrad();
}

void update(GPT2 *model, float lr, float beta1, float beta2, float eps, int weight_decay, int step){
    if(model->m_memory.empty()){
        assert(model->num_parameters > 0);
        model->m_memory = vector<float>(model->num_parameters, 0.0f);
        model->v_memory = vector<float>(model->num_parameters, 0.0f);
    }

    // precompute bias correction terms (same for all parameters)
    float bias_correction1 = 1.0f / (1.0f - powf(beta1, step));
    float bias_correction2 = 1.0f / (1.0f - powf(beta2, step));

    size_t idx = 0;
    for(auto param : model->params){
        auto weights = (float *) param->data();
        auto grads = (float *) param->grad()->data();
        auto n = param->NumElements();
        
        for(int i = 0; i < n; i++){
            auto w = weights[i];
            auto g = grads[i];
            float m = beta1 * model->m_memory[idx + i] + (1.0f - beta1) * g;       // update the first moment (momentum)
            float v = beta2 * model->v_memory[idx + i] + (1.0f - beta2) * g * g;   // update the second moment (RMSprop)
            float m_hat = m * bias_correction1;   
            float v_hat = v * bias_correction2;  
            
            // update
            model->m_memory[idx + i] = m;
            model->v_memory[idx + i] = v;
            weights[i] -= lr * (m_hat / (sqrtf(v_hat) + eps) + weight_decay * w);  // AdamW update rule
        }
        idx += n;
    }
}

void free(GPT2 *model){
    delete model->ctx;
}

float random_f32(uint64_t *state){  // Generates a uniform random float in [0.0f, 1.0f) using xorshift64*.
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return ((x * 0x2545F4914F6CDD1DULL) >> 40) / 16777216.0f;
}

int sample_mult(float *probs, int n, float coin){
    // sample index from probs (they must sum to 1!), coin is a random number in [0, 1), from random_f32()
    float sum = 0.0f;
    for(int i = 0; i < n; i++){
        sum += probs[i];
        if(coin < sum) return i;
    }
    return n - 1;  // should not reach here if probs sum to 1
}

int main(){
    GPT2 model;
    gpt2_build_from_checkpoint(&model, "data/gpt2_124M.bin");

    // training set and validation set
    const string tiny_shakespeare_train = "data/tinyshakespeare/tiny_shakespeare_train.bin";
    const string tiny_shakespeare_valid = "data/tinyshakespeare/tiny_shakespeare_val.bin";
    const string &train_token = tiny_shakespeare_train;
    const string &valid_token = tiny_shakespeare_valid;

    size_t B = 4;
    size_t T = 64;
    DataLoader train_loader, val_loader;
    dataloader_init(&train_loader, train_token.c_str(), B, T, 0, 1, 1);
    dataloader_init(&val_loader, valid_token.c_str(), B, T, 0, 1, 0);
    cout << "train dataset num_batches: " << train_loader.num_tokens / (B * T) << endl;
    cout << "val dataset num_batches: " << val_loader.num_tokens / (B * T) << endl;
    int val_num_batches = 5;

    // building the tokenizer
    Tokenizer tokenizer;
    tokenizer_init(&tokenizer, "data/gpt2_tokenizer.bin");

    // some memory for generating samples from the model
    uint64_t rng_state = 1137;
    const int gen_max_len = 128;
    int gen_tokens[B*T];


    // train the model
    timespec start_time{};
    timespec end_time{};
    for(int step = 0; step <= 1192; step++){
        // estimate the val loss every 10 step
        if(step % 1000 == 0){
            float val_loss = 0.0f;
            dataloader_reset(&val_loader);
            for(int i = 0; i < val_num_batches; i++){
                dataloader_next_batch(&val_loader);
                forward(&model, val_loader.inputs, val_loader.targets, B, T);
                val_loss += model.mean_loss;
            }
            val_loss /= val_num_batches;
            cout << "val_loss: " << val_loss << endl;
        }

        // every 20 steps, generate some samples from the model
        // if(step > 0 && step % 20 == 0){
        //     for(int i = 0; i < B * T; i++){
        //         gen_tokens[i] = tokenizer.eot_token;  // start with the <|endoftext|> token
        //     }
        //     cout << "Generating samples from the model..." << endl;
        //     for(int i = 1; i < gen_max_len; i++){
        //         forward(&model, gen_tokens, nullptr, B, T);
        //         float *probs = (float *) model.probs->data() + (size_t)(i - 1) * model.config.padding_vocab_size;  // (B, Vb)
        //         float coin = random_f32(&rng_state);
        //         int next_token = sample_mult(probs, model.config.padding_vocab_size, coin);
        //         gen_tokens[i] = next_token;
        //         if(tokenizer.init_ok){
        //             const char *token_str = tokenizer_decode(&tokenizer, next_token);
        //             safe_printf(token_str);
        //         }
        //         else{
        //             cout << next_token << " ";
        //         }
        //         cout << flush;
        //     }
        //     cout << "\n---\n";
        // }

        // training step
        clock_gettime(CLOCK_MONOTONIC, &start_time);
        dataloader_next_batch(&train_loader);
        forward(&model, train_loader.inputs, train_loader.targets, B, T);
        zero_grad(&model);
        backward(&model);
        update(&model, 1e-4f, 0.9f, 0.95f, 1e-8f, 0.0f, step + 1);
        clock_gettime(CLOCK_MONOTONIC, &end_time);
        double elapsed = (end_time.tv_sec - start_time.tv_sec) +
                         (end_time.tv_nsec - start_time.tv_nsec) / 1e9;
        cout << "step: " << step <<" train Loss: " << model.mean_loss << " (took " << elapsed* 1000<< " ms)" << std::endl;
    }

    gpt2_save_checkpoint(&model, "data/gpt2_124M_finetuned.bin");
    tokenizer_free(&tokenizer);
    dataloader_free(&train_loader);
    dataloader_free(&val_loader);
    free(&model);
}