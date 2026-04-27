/*
 * BhavyTr Core v1.0.0 - Simple Neural Network Example
 * Demonstrates building a small neural network
 */

#include "bhavytr/BhavyTr.h"
#include <stdio.h>
#include <math.h>
#include <stdlib.h>  /* ADD THIS for malloc and free */

/* Simple 2-layer neural network */
typedef struct {
    Tensor* W1;  /* First layer weights */
    Tensor* b1;  /* First layer bias */
    Tensor* W2;  /* Second layer weights */
    Tensor* b2;  /* Second layer bias */
} TwoLayerNet;

/* Initialize network with random weights */
TwoLayerNet* createNetwork(int inputSize, int hiddenSize, int outputSize) {
    TwoLayerNet* net = (TwoLayerNet*)malloc(sizeof(TwoLayerNet));
    if (!net) return NULL;
    
    /* Initialize weights with small random values */
    int32_t shapeW1[] = {inputSize, hiddenSize};
    int32_t shapeB1[] = {hiddenSize};
    int32_t shapeW2[] = {hiddenSize, outputSize};
    int32_t shapeB2[] = {outputSize};
    
    net->W1 = zerosTensor(shapeW1, 2, F32);
    net->b1 = zerosTensor(shapeB1, 1, F32);
    net->W2 = zerosTensor(shapeW2, 2, F32);
    net->b2 = zerosTensor(shapeB2, 1, F32);
    
    /* Initialize with small random values (simplified - using fixed values for demo) */
    for (int i = 0; i < inputSize; i++) {
        for (int j = 0; j < hiddenSize; j++) {
            int32_t idx[] = {i, j};
            setTensorFloat(net->W1, idx, 0.01f * (i + j));
        }
    }
    
    for (int i = 0; i < hiddenSize; i++) {
        for (int j = 0; j < outputSize; j++) {
            int32_t idx[] = {i, j};
            setTensorFloat(net->W2, idx, 0.01f * (i - j));
        }
    }
    
    return net;
}

/* Forward pass through network */
Tensor* forward(TwoLayerNet* net, Tensor* x) {
    /* Layer 1: h = ReLU(x * W1 + b1) */
    Tensor* h1 = addTensor(matmulTensor(x, net->W1), net->b1);
    Tensor* h = reluTensor(h1);
    freeTensor(h1);
    
    /* Layer 2: out = softmax(h * W2 + b2) */
    Tensor* out1 = addTensor(matmulTensor(h, net->W2), net->b2);
    Tensor* out = softmaxTensor(out1, 1);
    freeTensor(out1);
    freeTensor(h);
    
    return out;
}

/* Free network */
void freeNetwork(TwoLayerNet* net) {
    if (!net) return;
    freeTensor(net->W1);
    freeTensor(net->b1);
    freeTensor(net->W2);
    freeTensor(net->b2);
    free(net);
}

/* Cross-entropy loss */
float crossEntropyLoss(Tensor* predictions, Tensor* targets) {
    if (getTensorSize(predictions) != getTensorSize(targets)) return 0.0f;
    
    size_t size = getTensorSize(predictions);
    float* pred = (float*)getTensorData(predictions);
    float* target = (float*)getTensorData(targets);
    
    float loss = 0.0f;
    for (size_t i = 0; i < size; i++) {
        if (target[i] > 0.5f) {
            loss -= logf(pred[i] + 1e-7f);
        }
    }
    return loss / size;
}

int main() {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║          BhavyTr v1.0.0 - Neural Network Demo              ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");
    
    /* Network architecture: 4 inputs -> 3 hidden -> 2 outputs */
    TwoLayerNet* net = createNetwork(4, 3, 2);
    if (!net) {
        printf("Failed to create network\n");
        return 1;
    }
    
    /* Sample input (4 features) */
    int32_t inputShape[] = {1, 4};
    Tensor* x = zerosTensor(inputShape, 2, F32);
    
    /* Set input values */
    int32_t idx[] = {0, 0};
    setTensorFloat(x, idx, 0.5f);
    idx[1] = 1; setTensorFloat(x, idx, 0.2f);
    idx[1] = 2; setTensorFloat(x, idx, 0.8f);
    idx[1] = 3; setTensorFloat(x, idx, 0.1f);
    
    printf("Sample input:\n");
    printTensor(x);
    
    /* Forward pass */
    printf("\nPerforming forward pass...\n");
    Tensor* output = forward(net, x);
    printf("Network output (probabilities):\n");
    printTensor(output);
    
    /* Note: Training with backprop will come in v1.1 */
    printf("\nNote: Training with gradient descent will be added in v1.1\n");
    printf("Currently showing inference only.\n");
    
    /* Cleanup */
    freeTensor(x);
    freeTensor(output);
    freeNetwork(net);
    
    printf("\n✅ Neural network demo completed successfully!\n");
    return 0;
}