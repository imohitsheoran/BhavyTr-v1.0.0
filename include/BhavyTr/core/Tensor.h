#ifndef BHAVYTR_CORE_TENSOR_H
#define BHAVYTR_CORE_TENSOR_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ========== TYPES ========== */

typedef enum {
    F32 = 0,   /* float 4 bytes */
    F64 = 1,   /* double 8 bytes */
    I32 = 2,   /* int 4 bytes */
    I64 = 3,   /* long long 8 bytes */
    U8  = 4,   /* unsigned char 1 byte */
    BOOL= 5,   /* boolean */
} DataType;

typedef enum {
    CPU = 0,
    GPU = 1,
} DeviceType;

typedef enum {
    OK = 0,
    ERR_NULL = -1,
    ERR_MEM = -2,
    ERR_SHAPE = -3,
    ERR_TYPE = -4,
    ERR_DIM = -5,
    ERR_IDX = -6,
    ERR_VIEW = -7,
} ErrorCode;

/* Opaque tensor handle */
typedef struct Tensor Tensor;

/* ========== CREATE & DESTROY ========== */

Tensor* createTensor(const int32_t* shape, int ndim, DataType dtype);
Tensor* zerosTensor(const int32_t* shape, int ndim, DataType dtype);
Tensor* onesTensor(const int32_t* shape, int ndim, DataType dtype);
Tensor* copyTensor(const Tensor* t);
Tensor* viewTensor(const Tensor* t, const int32_t* newShape, int newNdim);
void freeTensor(Tensor* t);

/* ========== GETTERS ========== */

int getTensorNdim(const Tensor* t);
size_t getTensorSize(const Tensor* t);
int32_t getTensorDim(const Tensor* t, int dim);
DataType getTensorDtype(const Tensor* t);
DeviceType getTensorDevice(const Tensor* t);
void* getTensorData(const Tensor* t);

/* ========== SETTERS ========== */

void setTensorRequiresGrad(Tensor* t, bool requires);
bool tensorRequiresGrad(const Tensor* t);
void fillTensor(Tensor* t, double value);

/* ========== ELEMENT ACCESS ========== */

float getTensorFloat(const Tensor* t, const int32_t* idx);
void setTensorFloat(Tensor* t, const int32_t* idx, float value);

/* ========== UTILITIES ========== */

void printTensor(const Tensor* t);
void debugTensor(const Tensor* t);
bool sameShape(const Tensor* a, const Tensor* b);
bool isValidTensor(const Tensor* t);
const char* errorString(ErrorCode e);

#ifdef __cplusplus
}
#endif

#endif