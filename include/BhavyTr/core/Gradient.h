#ifndef BHAVYTR_CORE_GRADIENT_H
#define BHAVYTR_CORE_GRADIENT_H

#include "Tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ========== GRADIENT TRACKING ========== */

void backwardTensor(Tensor* t);
void zeroGradTensor(Tensor* t);
Tensor* getGradientTensor(Tensor* t);

/* ========== COMPUTATION GRAPH ========== */

typedef struct GraphNode GraphNode;

void clearGraph(void);
void printGraph(void);

/* For internal use - registers operations for autograd */
void registerAddGrad(Tensor* a, Tensor* b, Tensor* out);
void registerMulGrad(Tensor* a, Tensor* b, Tensor* out);
void registerMatmulGrad(Tensor* a, Tensor* b, Tensor* out);
void registerReluGrad(Tensor* input, Tensor* output);

#ifdef __cplusplus
}
#endif

#endif