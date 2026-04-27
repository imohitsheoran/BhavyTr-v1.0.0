/*
 * BhavyTr Core v1.0.0 - Matrix Operations Example
 * Demonstrates matrix multiplication, transpose, and elementwise ops
 */

#include "bhavytr/BhavyTr.h"
#include <stdio.h>

int main() {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║           BhavyTr v1.0.0 - Matrix Operations Demo          ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");
    
    /* ========== MATRIX MULTIPLICATION ========== */
    printf("1. Matrix Multiplication:\n");
    
    /* Create matrix A (2x3) */
    int32_t shapeA[] = {2, 3};
    Tensor* A = zerosTensor(shapeA, 2, F32);
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 3; j++) {
            int32_t idx[] = {i, j};
            setTensorFloat(A, idx, (float)(i * 3 + j + 1));
        }
    }
    printf("Matrix A (2x3):\n");
    printTensor(A);
    
    /* Create matrix B (3x2) */
    int32_t shapeB[] = {3, 2};
    Tensor* B = zerosTensor(shapeB, 2, F32);
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 2; j++) {
            int32_t idx[] = {i, j};
            setTensorFloat(B, idx, (float)(i * 2 + j + 1));
        }
    }
    printf("Matrix B (3x2):\n");
    printTensor(B);
    
    /* Multiply: C = A * B */
    Tensor* C = matmulTensor(A, B);
    printf("Matrix C = A * B (2x2):\n");
    printTensor(C);
    
    /* ========== TRANSPOSE ========== */
    printf("\n2. Matrix Transpose:\n");
    Tensor* AT = transposeTensor(A);
    printf("Original A (2x3):\n");
    printTensor(A);
    printf("Transpose A^T (3x2):\n");
    printTensor(AT);
    
    /* ========== ELEMENTWISE OPERATIONS ========== */
    printf("\n3. Elementwise Operations:\n");
    
    /* Create two 2x2 matrices */
    int32_t shape2x2[] = {2, 2};
    Tensor* X = onesTensor(shape2x2, 2, F32);
    Tensor* Y = onesTensor(shape2x2, 2, F32);
    
    /* Fill with values */
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 2; j++) {
            int32_t idx[] = {i, j};
            setTensorFloat(X, idx, (float)(i * 2 + j + 1));
            setTensorFloat(Y, idx, (float)((i * 2 + j + 1) * 2));
        }
    }
    
    printf("Matrix X:\n"); printTensor(X);
    printf("Matrix Y:\n"); printTensor(Y);
    
    Tensor* sum = addTensor(X, Y);
    printf("X + Y:\n"); printTensor(sum);
    
    Tensor* product = mulTensor(X, Y);
    printf("X * Y (elementwise):\n"); printTensor(product);
    
    /* ========== SCALAR OPERATIONS ========== */
    printf("\n4. Scalar Operations:\n");
    Tensor* scaled = mulScalar(X, 2.5f);
    printf("X * 2.5:\n"); printTensor(scaled);
    
    /* ========== REDUCTION OPERATIONS ========== */
    printf("\n5. Reduction Operations:\n");
    float sumAll = sumAllTensor(X);
    float meanAll = meanAllTensor(X);
    printf("Sum of all elements in X: %.2f\n", sumAll);
    printf("Mean of all elements in X: %.2f\n", meanAll);
    
    /* ========== ACTIVATION FUNCTIONS ========== */
    printf("\n6. Activation Functions:\n");
    Tensor* reluOut = reluTensor(X);
    printf("ReLU(X):\n"); printTensor(reluOut);
    
    Tensor* sigmoidOut = sigmoidTensor(X);
    printf("Sigmoid(X):\n"); printTensor(sigmoidOut);
    
    /* Cleanup */
    freeTensor(A);
    freeTensor(B);
    freeTensor(C);
    freeTensor(AT);
    freeTensor(X);
    freeTensor(Y);
    freeTensor(sum);
    freeTensor(product);
    freeTensor(scaled);
    freeTensor(reluOut);
    freeTensor(sigmoidOut);
    
    printf("\n✅ Matrix operations completed successfully!\n");
    return 0;
}