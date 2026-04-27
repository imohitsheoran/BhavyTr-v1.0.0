/*
 * BhavyTr Core v1.0.0 - Basic Tensor Example
 * Demonstrates creating, manipulating, and printing tensors
 */

#include "bhavytr/bhavyTr.h"
#include <stdio.h>

int main() {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║           BhavyTr v1.0.0 - Basic Tensor Demo               ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");
    
    /* ========== EXAMPLE 1: Create a 2x3 matrix ========== */
    printf("1. Creating a 2x3 matrix filled with ones:\n");
    int32_t shape[] = {2, 3};
    Tensor* a = onesTensor(shape, 2, F32);
    printTensor(a);
    
    /* ========== EXAMPLE 2: Access and modify elements ========== */
    printf("\n2. Modifying elements:\n");
    int32_t idx[] = {1, 2};  /* row 1, column 2 */
    setTensorFloat(a, idx, 99.0f);
    printf("Set a[1][2] = 99.0\n");
    printTensor(a);
    
    /* ========== EXAMPLE 3: Create from scratch ========== */
    printf("\n3. Creating and filling manually:\n");
    Tensor* b = zerosTensor(shape, 2, F32);
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 3; j++) {
            int32_t idx2[] = {i, j};
            setTensorFloat(b, idx2, (float)(i * 3 + j + 1));
        }
    }
    printTensor(b);
    
    /* ========== EXAMPLE 4: Views (reshape without copy) ========== */
    printf("\n4. Creating a view (reshape 2x3 to 1x6):\n");
    int32_t newShape[] = {1, 6};
    Tensor* view = viewTensor(b, newShape, 2);
    printTensor(view);
    printf("(View shares same memory - no copy!)\n");
    
    /* ========== EXAMPLE 5: Copy vs View behavior ========== */
    printf("\n5. Copy vs View - modifying original:\n");
    Tensor* copy = copyTensor(b);
    printf("Original: "); printTensor(b);
    printf("Copy:     "); printTensor(copy);
    printf("View:     "); printTensor(view);
    
    printf("\nFilling original with zeros...\n");
    fillTensor(b, 0.0f);
    printf("Original: "); printTensor(b);
    printf("Copy:     "); printTensor(copy);
    printf("View:     "); printTensor(view);
    printf("(Copy unchanged, View changed with original)\n");
    
    /* Cleanup */
    freeTensor(a);
    freeTensor(b);
    freeTensor(copy);
    freeTensor(view);
    
    printf("\n✅ Basic tensor operations completed successfully!\n");
    return 0;
}