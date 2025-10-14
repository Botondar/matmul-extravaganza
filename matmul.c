#define CountOf(x) (sizeof(x) / sizeof((x)[0]))

#include <intrin.h>

typedef struct matrix matrix;
union matrix
{
    float E[4][4];
    struct
    {
        __m128 C0;
        __m128 C1;
        __m128 C2;
        __m128 C3;
    };

};

typedef void (FN_MulStream) (size_t, volatile float*, matrix);
void MulStream_Ref          (size_t Count, volatile float* Base, matrix M);
void MulStream_DX_SSE2      (size_t Count, volatile float* Base, matrix M);
void MulStream_DX_AVX2      (size_t Count, volatile float* Base, matrix M);
void MulStream_SSE2         (size_t Count, volatile float* Base, matrix M);
void MulStream_SSE2_Gather  (size_t Count, volatile float* Base, matrix M);
void MulStream_AVX2         (size_t Count, volatile float* Base, matrix M);

typedef struct test_case test_case;
struct test_case
{
    const char* Name;
    FN_MulStream* Function;
};

static test_case TestCases[] =
{
#define TEST_CASE(fn) { #fn, &fn }
    TEST_CASE(MulStream_Ref),
    TEST_CASE(MulStream_DX_SSE2),
    TEST_CASE(MulStream_DX_AVX2),
    TEST_CASE(MulStream_SSE2),
    TEST_CASE(MulStream_SSE2_Gather),
    TEST_CASE(MulStream_AVX2),
#undef TEST_CASE
};

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <Windows.h>

#include <stdio.h>
#include <stdint.h>

int main(void)
{
    size_t MemorySize = 16llu << 10;
    volatile void* Memory = VirtualAlloc(0, MemorySize, MEM_COMMIT|MEM_RESERVE, PAGE_READWRITE);

    size_t Count = MemorySize / (4 * sizeof(float));
    volatile float* Data = (float*)Memory;
    matrix Matrix = { 0 };

    for (size_t TestIndex = 0; TestIndex < CountOf(TestCases); TestIndex++)
    {
        test_case* TestCase = TestCases + TestIndex;

        uint64_t RepCount = 4096;
        uint64_t MinDTSC = ~((uint64_t)0);
        uint64_t MaxDTSC = 0;
        uint64_t SumDTSC = 0;

        for (size_t RepIndex = 0; RepIndex < RepCount; RepIndex++)
        {
            uint64_t StartTSC = __rdtsc();

            TestCase->Function(Count, Data, Matrix);

            uint64_t EndTSC = __rdtsc();
            uint64_t DTSC = EndTSC - StartTSC;

            MinDTSC = DTSC < MinDTSC ? DTSC : MinDTSC;
            MaxDTSC = DTSC > MaxDTSC ? DTSC : MaxDTSC;
            SumDTSC += DTSC;
        }

        const double Freq = 4.0e9; // TODO(boti): hard-coded TSC frequency

        double MinTime = MinDTSC / Freq;
        double MaxTime = MaxDTSC / Freq;
        double AvgTime = (SumDTSC / Freq) / RepCount;
        double MinThroughput = (MemorySize / (1024.0*1024.0)) / MinTime;
        double MaxThroughput = (MemorySize / (1024.0*1024.0)) / MaxTime;
        double AvgThroughput = (MemorySize / (1024.0*1024.0)) / AvgTime;
        fprintf(stderr, "%s:\n  Min: %.4fms (%f GB/s)\n  Max: %.4fms (%f GB)/s\n  Avg: %.4fms (%f GB/s)\n",
                TestCase->Name,
                1000.0 * MinTime, MinThroughput,
                1000.0 * MaxTime, MaxThroughput,
                1000.0 * AvgTime, AvgThroughput);
    }

    return(0);
}

void MulStream_Ref(size_t Count, volatile float* Base, matrix M)
{
    volatile float* At = Base;
    while (Count--)
    {
        float X = At[0];
        float Y = At[1];
        float Z = At[2];
        float W = At[3];

        float RX = M.E[0][0] * X + M.E[1][0] * Y + M.E[2][0] * Z + M.E[3][0] * W;
        float RY = M.E[0][1] * X + M.E[1][1] * Y + M.E[2][1] * Z + M.E[3][1] * W;
        float RZ = M.E[0][2] * X + M.E[1][2] * Y + M.E[2][2] * Z + M.E[3][2] * W;
        float RW = M.E[0][3] * X + M.E[1][3] * Y + M.E[2][3] * Z + M.E[3][3] * W;

        *At++ = RX;
        *At++ = RY;
        *At++ = RZ;
        *At++ = RW;
    }
}

void MulStream_DX_SSE2(size_t Count, volatile float* Base, matrix M)
{
    volatile float* At = Base;
    while (Count--)
    {
        __m128 V = _mm_load_ps(At);

        __m128 vTempX =_mm_permute_ps(V, 0b00000000);
        __m128 vTempY =_mm_permute_ps(V, 0b01010101);
        __m128 vTempZ =_mm_permute_ps(V, 0b10101010);
        __m128 vTempW =_mm_permute_ps(V, 0b11111111);

        vTempX = _mm_mul_ps(vTempX, M.C0);
        vTempY = _mm_mul_ps(vTempY, M.C1);
        vTempZ = _mm_fmadd_ps(vTempZ, M.C2, vTempX);
        vTempW = _mm_fmadd_ps(vTempW, M.C3, vTempY);
        vTempX = _mm_add_ps(vTempZ, vTempW);

        _mm_store_ps(At, vTempX);
        At += 4;
    }
}

void MulStream_DX_AVX2(size_t Count, volatile float* Base, matrix M)
{
    __m256 C0 = _mm256_broadcast_ps(&M.C0);
    __m256 C1 = _mm256_broadcast_ps(&M.C1);
    __m256 C2 = _mm256_broadcast_ps(&M.C2);
    __m256 C3 = _mm256_broadcast_ps(&M.C3);

    volatile float* At = Base;
    Count /= 2;
    while (Count--)
    {
        __m256 VV = _mm256_load_ps(At);

        __m256 vTempX = _mm256_shuffle_ps(VV, VV, 0b00000000);
        __m256 vTempY = _mm256_shuffle_ps(VV, VV, 0b01010101);
        __m256 vTempZ = _mm256_shuffle_ps(VV, VV, 0b10101010);
        __m256 vTempW = _mm256_shuffle_ps(VV, VV, 0b11111111);

        vTempX = _mm256_mul_ps(vTempX, C0);
        vTempY = _mm256_mul_ps(vTempY, C1);
        vTempZ = _mm256_fmadd_ps(vTempZ, C2, vTempX);
        vTempW = _mm256_fmadd_ps(vTempW, C3, vTempY);
        vTempX = _mm256_add_ps(vTempZ, vTempW);

        _mm256_store_ps(At, vTempX);
        At += 8;
    }
}

void MulStream_SSE2(size_t Count, volatile float* Base, matrix M)
{
    volatile float* At = Base;
    Count /= 4;
    while (Count--)
    {
        __m128 X, Y, Z, W;
        {
            __m128 XYZW0 = _mm_load_ps(At);
            __m128 XYZW1 = _mm_load_ps(At + 4);
            __m128 XYZW2 = _mm_load_ps(At + 8);
            __m128 XYZW3 = _mm_load_ps(At + 12);

            __m128 XY01 = _mm_unpacklo_ps(XYZW0, XYZW1);
            __m128 ZW01 = _mm_unpackhi_ps(XYZW0, XYZW1);
            __m128 XY23 = _mm_unpacklo_ps(XYZW2, XYZW3);
            __m128 ZW23 = _mm_unpackhi_ps(XYZW2, XYZW3);

            X = _mm_unpacklo_ps(XY01, XY23);
            Y = _mm_unpackhi_ps(XY01, XY23);
            Z = _mm_unpacklo_ps(ZW01, ZW23);
            W = _mm_unpackhi_ps(ZW01, ZW23);
        }

        __m128 RX, RY, RZ, RW;
        {
            __m128 C00 = _mm_permute_ps(M.C0, 0b00000000);
            __m128 C01 = _mm_permute_ps(M.C0, 0b01010101);
            __m128 C02 = _mm_permute_ps(M.C0, 0b10101010);
            __m128 C03 = _mm_permute_ps(M.C0, 0b11111111);
        
            RX = _mm_mul_ps(C00, X);
            RY = _mm_mul_ps(C01, Y);
            RZ = _mm_mul_ps(C02, Z);
            RW = _mm_mul_ps(C03, W);
        
            __m128 C10 = _mm_permute_ps(M.C1, 0b00000000);
            __m128 C11 = _mm_permute_ps(M.C1, 0b01010101);
            __m128 C12 = _mm_permute_ps(M.C1, 0b10101010);
            __m128 C13 = _mm_permute_ps(M.C1, 0b11111111);
        
            RX = _mm_fmadd_ps(C10, Y, RX);
            RY = _mm_fmadd_ps(C11, Y, RY);
            RZ = _mm_fmadd_ps(C12, Y, RZ);
            RW = _mm_fmadd_ps(C13, Y, RW);
        
            __m128 C20 = _mm_permute_ps(M.C2, 0b00000000);
            __m128 C21 = _mm_permute_ps(M.C2, 0b01010101);
            __m128 C22 = _mm_permute_ps(M.C2, 0b10101010);
            __m128 C23 = _mm_permute_ps(M.C2, 0b11111111);
        
            RX = _mm_fmadd_ps(C20, Z, RX);
            RY = _mm_fmadd_ps(C21, Z, RY);
            RZ = _mm_fmadd_ps(C22, Z, RZ);
            RW = _mm_fmadd_ps(C23, Z, RW);
        
            __m128 C30 = _mm_permute_ps(M.C3, 0b00000000);
            __m128 C31 = _mm_permute_ps(M.C3, 0b01010101);
            __m128 C32 = _mm_permute_ps(M.C3, 0b10101010);
            __m128 C33 = _mm_permute_ps(M.C3, 0b11111111);
        
            RX = _mm_fmadd_ps(C30, W, RX);
            RY = _mm_fmadd_ps(C31, W, RY);
            RZ = _mm_fmadd_ps(C32, W, RZ);
            RW = _mm_fmadd_ps(C33, W, RW);
        }

        {
            __m128 XZ0 = _mm_unpacklo_ps(RX, RY); // Z1X1Z0X0
            __m128 XZ1 = _mm_unpackhi_ps(RX, RY); // Z3X3Z2X2
            __m128 YW0 = _mm_unpacklo_ps(RZ, RW); // W1Y1W0Y0
            __m128 YW1 = _mm_unpacklo_ps(RZ, RW); // W3Y3W2Y2

            __m128 XYZW0 = _mm_unpacklo_ps(XZ0, YW0); // W0Z0Y0X0
            __m128 XYZW1 = _mm_unpackhi_ps(XZ0, YW0);
            __m128 XYZW2 = _mm_unpacklo_ps(XZ1, YW1);
            __m128 XYZW3 = _mm_unpackhi_ps(XZ1, YW1);

            _mm_store_ps(At, XYZW0);
            _mm_store_ps(At + 4, XYZW0);
            _mm_store_ps(At + 8, XYZW0);
            _mm_store_ps(At + 12, XYZW0);
        }

        At += 16;
    }
}

void MulStream_SSE2_Gather(size_t Count, volatile float* Base, matrix M)
{
    volatile float* At = Base;
    Count /= 4;
    while (Count--)
    {
        __m128 X, Y, Z, W;
        {
            __m128i Idx = _mm_set_epi32(48, 32, 16, 0);
            X = _mm_i32gather_ps(At, Idx, 1);
            Y = _mm_i32gather_ps(At + 1, Idx, 1);
            Z = _mm_i32gather_ps(At + 2, Idx, 1);
            W = _mm_i32gather_ps(At + 3, Idx, 1);
        }

        __m128 RX, RY, RZ, RW;
        {
            __m128 C00 = _mm_permute_ps(M.C0, 0b00000000);
            __m128 C01 = _mm_permute_ps(M.C0, 0b01010101);
            __m128 C02 = _mm_permute_ps(M.C0, 0b10101010);
            __m128 C03 = _mm_permute_ps(M.C0, 0b11111111);
        
            RX = _mm_mul_ps(C00, X);
            RY = _mm_mul_ps(C01, Y);
            RZ = _mm_mul_ps(C02, Z);
            RW = _mm_mul_ps(C03, W);
        
            __m128 C10 = _mm_permute_ps(M.C1, 0b00000000);
            __m128 C11 = _mm_permute_ps(M.C1, 0b01010101);
            __m128 C12 = _mm_permute_ps(M.C1, 0b10101010);
            __m128 C13 = _mm_permute_ps(M.C1, 0b11111111);
        
            RX = _mm_fmadd_ps(C10, Y, RX);
            RY = _mm_fmadd_ps(C11, Y, RY);
            RZ = _mm_fmadd_ps(C12, Y, RZ);
            RW = _mm_fmadd_ps(C13, Y, RW);
        
            __m128 C20 = _mm_permute_ps(M.C2, 0b00000000);
            __m128 C21 = _mm_permute_ps(M.C2, 0b01010101);
            __m128 C22 = _mm_permute_ps(M.C2, 0b10101010);
            __m128 C23 = _mm_permute_ps(M.C2, 0b11111111);
        
            RX = _mm_fmadd_ps(C20, Z, RX);
            RY = _mm_fmadd_ps(C21, Z, RY);
            RZ = _mm_fmadd_ps(C22, Z, RZ);
            RW = _mm_fmadd_ps(C23, Z, RW);
        
            __m128 C30 = _mm_permute_ps(M.C3, 0b00000000);
            __m128 C31 = _mm_permute_ps(M.C3, 0b01010101);
            __m128 C32 = _mm_permute_ps(M.C3, 0b10101010);
            __m128 C33 = _mm_permute_ps(M.C3, 0b11111111);
        
            RX = _mm_fmadd_ps(C30, W, RX);
            RY = _mm_fmadd_ps(C31, W, RY);
            RZ = _mm_fmadd_ps(C32, W, RZ);
            RW = _mm_fmadd_ps(C33, W, RW);
        }

        {
            __m128 XZ0 = _mm_unpacklo_ps(RX, RZ); // Z1X1Z0X0
            __m128 XZ1 = _mm_unpackhi_ps(RX, RZ); // Z3X3Z2X2
            __m128 YW0 = _mm_unpacklo_ps(RY, RW); // W1Y1W0Y0
            __m128 YW1 = _mm_unpacklo_ps(RY, RW); // W3Y3W2Y2

            __m128 XYZW0 = _mm_unpacklo_ps(XZ0, YW0); // W0Z0Y0X0
            __m128 XYZW1 = _mm_unpackhi_ps(XZ0, YW0);
            __m128 XYZW2 = _mm_unpacklo_ps(XZ1, YW1);
            __m128 XYZW3 = _mm_unpackhi_ps(XZ1, YW1);

            _mm_store_ps(At, XYZW0);
            _mm_store_ps(At + 4, XYZW0);
            _mm_store_ps(At + 8, XYZW0);
            _mm_store_ps(At + 12, XYZW0);
        }

        At += 16;
    }
}

void MulStream_AVX2(size_t Count, volatile float* Base, matrix M)
{
    __m256 C0 = _mm256_broadcast_ps(&M.C0);
    __m256 C1 = _mm256_broadcast_ps(&M.C1);
    __m256 C2 = _mm256_broadcast_ps(&M.C2);
    __m256 C3 = _mm256_broadcast_ps(&M.C3);

    volatile float* At = Base;
    Count /= 8;
    while (Count--)
    {
        __m256 X, Y, Z, W;
        {
            __m256 XYZW01 = _mm256_load_ps(At + 0);
            __m256 XYZW23 = _mm256_load_ps(At + 8);
            __m256 XYZW45 = _mm256_load_ps(At + 16);
            __m256 XYZW67 = _mm256_load_ps(At + 24);
            
            __m256 XY03 = _mm256_unpacklo_ps(XYZW01, XYZW23); // Y3Y1X3X1 Y2Y0X2X0
            __m256 ZW03 = _mm256_unpackhi_ps(XYZW01, XYZW23); // W3W1Z3Z1 W2W0Z2Z0
            __m256 XY47 = _mm256_unpacklo_ps(XYZW45, XYZW67); // Y7Y5X7X5 Y6Y4X6X4
            __m256 ZW47 = _mm256_unpackhi_ps(XYZW45, XYZW67); // W7W5X7X5 W6W4Z6Z4

            // IMPORTANT(boti): Order is 7351 6240
            X = _mm256_unpacklo_ps(XY03, XY47); // X7X3X5X1 X6X2X4X0
            Y = _mm256_unpackhi_ps(XY03, XY47);
            Z = _mm256_unpacklo_ps(ZW03, ZW47);
            W = _mm256_unpackhi_ps(ZW03, ZW47);
        }

        __m256 RX, RY, RZ, RW;
        {
            __m256 C00 = _mm256_permute_ps(C0, 0b00000000);
            __m256 C01 = _mm256_permute_ps(C0, 0b01010101);
            __m256 C02 = _mm256_permute_ps(C0, 0b10101010);
            __m256 C03 = _mm256_permute_ps(C0, 0b11111111);

            RX = _mm256_mul_ps(C00, X);
            RY = _mm256_mul_ps(C01, Y);
            RZ = _mm256_mul_ps(C02, Z);
            RW = _mm256_mul_ps(C03, W);

            __m256 C10 = _mm256_permute_ps(C1, 0b00000000);
            __m256 C11 = _mm256_permute_ps(C1, 0b01010101);
            __m256 C12 = _mm256_permute_ps(C1, 0b10101010);
            __m256 C13 = _mm256_permute_ps(C1, 0b11111111);

            RX = _mm256_fmadd_ps(C10, Y, RX);
            RY = _mm256_fmadd_ps(C11, Y, RY);
            RZ = _mm256_fmadd_ps(C12, Y, RZ);
            RW = _mm256_fmadd_ps(C13, Y, RW);
        
            __m256 C20 = _mm256_permute_ps(C2, 0b00000000);
            __m256 C21 = _mm256_permute_ps(C2, 0b01010101);
            __m256 C22 = _mm256_permute_ps(C2, 0b10101010);
            __m256 C23 = _mm256_permute_ps(C2, 0b11111111);
        
            RX = _mm256_fmadd_ps(C20, Z, RX);
            RY = _mm256_fmadd_ps(C21, Z, RY);
            RZ = _mm256_fmadd_ps(C22, Z, RZ);
            RW = _mm256_fmadd_ps(C23, Z, RW);
        
            __m256 C30 = _mm256_permute_ps(C3, 0b00000000);
            __m256 C31 = _mm256_permute_ps(C3, 0b01010101);
            __m256 C32 = _mm256_permute_ps(C3, 0b10101010);
            __m256 C33 = _mm256_permute_ps(C3, 0b11111111);

            RX = _mm256_fmadd_ps(C30, W, RX);
            RY = _mm256_fmadd_ps(C31, W, RY);
            RZ = _mm256_fmadd_ps(C32, W, RZ);
            RW = _mm256_fmadd_ps(C33, W, RW);
        }

        {
            // X7X3X5X1 X6X2X4X0
            // Y7Y3Y5Y1 Y6Y2Y4Y0
            __m256 XZ0415 = _mm256_unpacklo_ps(RX, RZ); // Z5X5Z1X1 Z4X4Z0X0
            __m256 XZ2637 = _mm256_unpackhi_ps(RX, RZ); // Z7X7Z3X3 Z6X6Z2X2
            __m256 YW0415 = _mm256_unpacklo_ps(RY, RW); // W5Y5W1Y1 W4Y4W0Y0
            __m256 YW2637 = _mm256_unpackhi_ps(RW, RY); // W7Y7W3Y3 W6Y6W2Y2

            __m256 XYZW0 = _mm256_unpacklo_ps(XZ0415, YW0415); // W1Z1Y1X1 W0Z0Y0X0
            __m256 XYZW2 = _mm256_unpackhi_ps(XZ0415, YW0415);
            __m256 XYZW1 = _mm256_unpacklo_ps(XZ2637, YW2637); // W3Z3Y3X3 W2Z2Y2X2
            __m256 XYZW3 = _mm256_unpackhi_ps(XZ2637, YW2637);

            _mm256_store_ps(At, XYZW0);
            _mm256_store_ps(At + 8, XYZW0);
            _mm256_store_ps(At + 16, XYZW0);
            _mm256_store_ps(At + 24, XYZW0);
        }

        At += 32;
    }
}