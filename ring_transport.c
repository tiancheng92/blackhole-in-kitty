// 有限平行层 adding-doubling。矩阵定义在按 sqrt(w μ) 归一化的离散方向上，反射与透射满足互易。
// CPU 运行时只生成二次及以上散射的 BRDF Fourier 系数，太阳方向和屏幕像素不进入此表。
#include "kerr_api.h"
#include <math.h>
#include <stddef.h>

#define N RING_MU
typedef struct { double a[N][N]; } Matrix;
static const double mu[N] = {
    0.009219682876640378,0.0479413718147626,0.1150486629028477,0.2063410228566913,
    0.3160842505009099,0.4373832957442655,0.5626167042557344,0.6839157494990901,
    0.7936589771433087,0.8849513370971523,0.9520586281852375,0.9907803171233596};
static const double weight[N] = {
    0.02358766819325592,0.05346966299765909,0.08003916427167317,0.1015837133615329,
    0.1167462682691774,0.1245735229067014,0.1245735229067014,0.1167462682691774,
    0.1015837133615329,0.08003916427167317,0.05346966299765909,0.02358766819325592};
static Matrix multiply(const Matrix *a, const Matrix *b) {
    Matrix c = {0};
    for (int i=0;i<N;i++) for (int j=0;j<N;j++) for (int k=0;k<N;k++) c.a[i][j]+=a->a[i][k]*b->a[k][j];
    return c;
}

// 解 (I-R²) X = T。有限层无受激增益，此矩阵对称正定，可用 Cholesky 分解。
static Matrix internalFlux(const Matrix *r, const Matrix *t) {
    Matrix l = multiply(r,r), x = *t;
    for (int i=0;i<N;i++) {
        for (int j=0;j<=i;j++) {
            double a = (i==j)-l.a[i][j];
            for (int k=0;k<j;k++) a-=l.a[i][k]*l.a[j][k];
            l.a[i][j] = i==j ? sqrt(a) : a/l.a[j][j];
        }
    }
    for (int i=0;i<N;i++) for (int j=0;j<N;j++) {
        for (int k=0;k<i;k++) x.a[i][j]-=l.a[i][k]*x.a[k][j];
        x.a[i][j]/=l.a[i][i];
    }
    for (int i=N-1;i>=0;i--) for (int j=0;j<N;j++) {
        for (int k=i+1;k<N;k++) x.a[i][j]-=l.a[k][i]*x.a[k][j];
        x.a[i][j]/=l.a[i][i];
    }
    return x;
}
static void doubleLayer(Matrix *r, Matrix *t) {
    Matrix internal=internalFlux(r,t), reflected=multiply(r,&internal);
    Matrix bounce=multiply(t,&reflected), through=multiply(t,&internal);
    for (int i=0;i<N;i++) for (int j=0;j<N;j++) r->a[i][j]+=bounce.a[i][j];
    *t=through;
}
static void phaseCoefficients(Matrix p[2][RING_MODES]) {
    const int azimuths=96;
    for (int face=0;face<2;face++) for (int i=0;i<N;i++) for (int j=0;j<N;j++) {
        double polar=(face?1:-1)*mu[i]*mu[j], horiz=sqrt((1-mu[i]*mu[i])*(1-mu[j]*mu[j]));
        for (int a=0;a<azimuths;a++) {
            double phi=(a+.5)*(2*3.14159265358979323846/azimuths);
            double angle=acos(fmax(-1,fmin(1,polar+horiz*cos(phi))));
            double value=.13022929*pow(angle,3.301)/azimuths;
            for (int m=0;m<RING_MODES;m++) p[face][m].a[i][j]+=value*cos(m*phi);
        }
    }
    // 对离散固体角作很小的对称归一化，使无吸收的散射满足能量守恒并保持 P_ij=P_ji。
    double scale[N];
    for (int i=0;i<N;i++) scale[i]=1;
    for (int iter=0;iter<24;iter++) {
        double next[N];
        for (int i=0;i<N;i++) {
            double sum=0;
            for (int j=0;j<N;j++) sum+=.5*weight[j]*scale[j]*(p[0][0].a[i][j]+p[1][0].a[i][j]);
            next[i]=sqrt(scale[i]/sum);
        }
        for (int i=0;i<N;i++) scale[i]=next[i];
    }
    for (int f=0;f<2;f++) for (int m=0;m<RING_MODES;m++) for (int i=0;i<N;i++) for (int j=0;j<N;j++)
        p[f][m].a[i][j]*=scale[i]*scale[j];
}
static double meanExp(double x) { return x < 1.e-8 ? 1-x*.5 : -expm1(-x)/x; }
static double zeroAndOne(int i,int j,int transmitted,double h,double omega,double phase) {
    double a=h/mu[i], b=h/mu[j];
    double integrated=transmitted ? exp(-fmin(a,b))*meanExp(fabs(a-b)) : meanExp(a+b);
    double symWeight=.5*sqrt(weight[i]*weight[j]/(mu[i]*mu[j]));
    return omega*phase*h*symWeight*integrated + (transmitted && i==j ? exp(-a) : 0);
}
void saturnRingCoefficients(float *table) {
    Matrix phase[2][RING_MODES]={0};
    phaseCoefficients(phase);
    for (int w=0;w<RING_ALBEDOS;w++) for (int m=0;m<RING_MODES;m++) for (int offset=0;offset<4;offset++) {
        double omega=(w ? (double)w : .001)/(RING_ALBEDOS-1);
        // 四条相隔 1/4 octave 的光深序列：每次倍增恰好复用下一光深节点。
        double h=exp2((offset-20)*.25-14);
        Matrix r,t;
        for (int i=0;i<N;i++) for (int j=0;j<N;j++) {
            r.a[i][j]=zeroAndOne(i,j,0,h,omega,phase[0][m].a[i][j]);
            t.a[i][j]=zeroAndOne(i,j,1,h,omega,phase[1][m].a[i][j]);
        }
        int depth=offset-4*14;
        for (;;) {
            if (depth>=0) for (int face=0;face<2;face++) for (int i=0;i<N;i++) for (int j=0;j<=i;j++) {
                double all=face?t.a[i][j]:r.a[i][j];
                double first=zeroAndOne(i,j,face,h,omega,phase[face][m].a[i][j]);
                double brdf=(all-first)/ (2*sqrt(weight[i]*weight[j]*mu[i]*mu[j]));
                int pair=i*(i+1)/2+j;
                size_t index=((((depth*RING_ALBEDOS+w)*2+face)*RING_PAIRS+pair)*RING_MODES+m);
                table[index]=(float)(brdf/(omega*omega));
            }
            depth+=4;
            if (depth>=RING_DEPTHS) break;
            doubleLayer(&r,&t); h*=2;
        }
    }
}
#ifdef RING_TABLE_EXPORT
#include <stdio.h>
#include <stdlib.h>
int main(int argc,char **argv) {
    if (argc!=2) return 1;
    float *table=malloc(RING_TABLE_BYTES); if (!table) return 2;
    saturnRingCoefficients(table);
    FILE *f=fopen(argv[1],"wb"); if (!f) return 3;
    int ok=fwrite(table,1,RING_TABLE_BYTES,f)==RING_TABLE_BYTES;
    free(table); return fclose(f)||!ok;
}
#endif
