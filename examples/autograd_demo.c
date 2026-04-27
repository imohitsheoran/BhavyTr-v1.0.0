/*
 * BhavyTr Core v1.0.0 - Autograd Demonstration
 * Shows automatic differentiation and gradient computation
 */

#include "bhavytr/bhavyTr.h"
#include <stdio.h>

int main() {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║           BhavyTr v1.0.0 - Autograd Demo                   ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");
    
    /* ========== EXAMPLE 1: Simple scalar gradient ========== */
    printf("1. Computing gradient of y = x^2 at x = 3:\n");
    
    int32_t scalarShape[] = {1};
    Tensor* x = onesTensor(scalarShape, 1, F32);
    setTensorFloat(x, (int32_t[]){0}, 3.0f);
    setTensorRequiresGrad(x, true);
    
    /* y = x * x */
    Tensor* y = mulTensor(x, x);
    printTensor(y);
    
    /* Backward pass - computes dy/dx = 2*x = 6 */
    backwardTensor(y);
    
    /* Get gradient */
    Tensor* gradX = getGradientTensor(x);
    printf("dy/dx at x=3: ");
    printTensor(gradX);
    printf("(Expected: 6.0)\n");
    
    freeTensor(gradX);
    freeTensor(y);
    zeroGradTensor(x);  /* Reset gradients */
    
    /* ========== EXAMPLE 2: Linear function ========== */
    printf("\n2. Computing gradient of z = 2*x + y:\n");
    
    int32_t shape2[] = {2, 2};
    Tensor* a = onesTensor(shape2, 2, F32);
    Tensor* b = onesTensor(shape2, 2, F32);
    
    /* Fill with values */
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 2; j++) {
            int32_t idx2[] = {i, j};
            setTensorFloat(a, idx2, (float)(i * 2 + j + 1));
            setTensorFloat(b, idx2, (float)((i * 2 + j + 1) * 2));
        }
    }
    
    setTensorRequiresGrad(a, true);
    setTensorRequiresGrad(b, true);
    
    printf("a:\n"); printTensor(a);
    printf("b:\n"); printTensor(b);
    
    /* c = a * 2 + b */
    Tensor* a2 = mulScalar(a, 2.0f);
    Tensor* c = addTensor(a2, b);
    printf("c = 2*a + b:\n"); printTensor(c);
    
    /* Backward pass */
    backwardTensor(c);
    
    /* Gradients should be: dc/da = 2, dc/db = 1 */
    Tensor* gradA = getGradientTensor(a);
    Tensor* gradB = getGradientTensor(b);
    
    printf("dc/da (should be all 2.0):\n"); printTensor(gradA);
    printf("dc/db (should be all 1.0):\n"); printTensor(gradB);
    
    freeTensor(a2);
    freeTensor(c);
    freeTensor(gradA);
    freeTensor(gradB);
    zeroGradTensor(a);
    zeroGradTensor(b);
    
    /* ========== EXAMPLE 3: Matrix multiplication with autograd ========== */
    printf("\n3. Computing gradients for matrix multiplication:\n");
    
    int32_t matShape[] = {2, 2};
    Tensor* M = onesTensor(matShape, 2, F32);
    Tensor* N = onesTensor(matShape, 2, F32);
    
    /* Fill with values */
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 2; j++) {
            int32_t idx2[] = {i, j};
            setTensorFloat(M, idx2, (float)(i * 2 + j + 1));
            setTensorFloat(N, idx2, (float)(i + j + 1));
        }
    }
    
    setTensorRequiresGrad(M, true);
    setTensorRequiresGrad(N, true);
    
    printf("M:\n"); printTensor(M);
    printf("N:\n"); printTensor(N);
    
    /* P = M * N */
    Tensor* P = matmulTensor(M, N);
    printf("P = M * N:\n"); printTensor(P);
    
    /* Backward pass */
    backwardTensor(P);
    
    Tensor* gradM = getGradientTensor(M);
    Tensor* gradN = getGradientTensor(N);
    
    printf("Gradient w.r.t M:\n"); printTensor(gradM);
    printf("Gradient w.r.t N:\n"); printTensor(gradN);
    
    /* ========== EXAMPLE 4: ReLU activation gradient ========== */
    printf("\n4. Computing gradients through ReLU activation:\n");
    
    int32_t reluShape[] = {2, 3};
    Tensor* input = onesTensor(reluShape, 2, F32);
    
    /* Mix positive and negative values */
    int32_t posIdx[] = {0, 0}; setTensorFloat(input, posIdx, 2.0f);
    int32_t zeroIdx[] = {0, 1}; setTensorFloat(input, zeroIdx, 0.0f);
    int32_t negIdx[] = {0, 2}; setTensorFloat(input, negIdx, -1.0f);
    int32_t pos2Idx[] = {1, 0}; setTensorFloat(input, pos2Idx, 3.0f);
    
    setTensorRequiresGrad(input, true);
    
    printf("Input (mix of positive, zero, negative):\n");
    printTensor(input);
    
    /* ReLU: relu(x) = max(0, x) */
    Tensor* reluOut = reluTensor(input);
    printf("ReLU output:\n"); printTensor(reluOut);
    
    /* Gradient should be 1 for positive inputs, 0 for zero/negative */
    backwardTensor(reluOut);
    
    Tensor* gradInput = getGradientTensor(input);
    printf("Gradient w.r.t input (1 for x>0, 0 otherwise):\n");
    printTensor(gradInput);
    
    /* Cleanup */
    freeTensor(x);
    freeTensor(a);
    freeTensor(b);
    freeTensor(M);
    freeTensor(N);
    freeTensor(P);
    freeTensor(gradM);
    freeTensor(gradN);
    freeTensor(input);
    freeTensor(reluOut);
    freeTensor(gradInput);
    
    printf("\n✅ Autograd demo completed successfully!\n");
    printf("\n💡 Tip: In v1.1 we'll add gradient-based optimization (SGD, Adam)\n");
    
    return 0;
}