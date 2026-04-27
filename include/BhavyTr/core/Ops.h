#ifndef BHAVYTR_CORE_OPS_H
#define BHAVYTR_CORE_OPS_H

#include "Tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ========== ELEMENTWISE OPERATIONS ========== */

Tensor* addTensor(Tensor* a, Tensor* b);
Tensor* subTensor(Tensor* a, Tensor* b);
Tensor* mulTensor(Tensor* a, Tensor* b);
Tensor* divTensor(Tensor* a, Tensor* b);
Tensor* negTensor(Tensor* t);
Tensor* expTensor(Tensor* t);
Tensor* logTensor(Tensor* t);
Tensor* sqrtTensor(Tensor* t);

/* Scalar operations */
Tensor* addScalar(Tensor* t, float scalar);
Tensor* mulScalar(Tensor* t, float scalar);

/* ========== ACTIVATION FUNCTIONS ========== */

Tensor* reluTensor(Tensor* t);
Tensor* sigmoidTensor(Tensor* t);
Tensor* tanhTensor(Tensor* t);
Tensor* softmaxTensor(Tensor* t, int axis);

/* ========== MATRIX OPERATIONS ========== */

Tensor* matmulTensor(Tensor* a, Tensor* b);
Tensor* transposeTensor(Tensor* t);
Tensor* reshapeTensor(Tensor* t, const int32_t* newShape, int newNdim);

/* ========== REDUCTION OPERATIONS ========== */

Tensor* sumTensor(Tensor* t, int axis);
Tensor* meanTensor(Tensor* t, int axis);
Tensor* maxTensor(Tensor* t, int axis);
Tensor* minTensor(Tensor* t, int axis);
float sumAllTensor(Tensor* t);
float meanAllTensor(Tensor* t);

#ifdef __cplusplus
}
#endif

#endif