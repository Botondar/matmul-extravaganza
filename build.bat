@echo off

cl -nologo -arch:AVX2 -volatile:iso -Oi -O2 matmul.c