// kernel logistic regression (L2, free intercept), nested CV, many label vectors. float64.
#include <math.h>
#include <stdlib.h>
#include <string.h>
#define N 320
static int chol(double*A,int n){for(int j=0;j<n;j++){double*Aj=A+j*N;
  for(int k=0;k<j;k++){} 
  double s=Aj[j];for(int k=0;k<j;k++)s-=Aj[k]*Aj[k];if(s<=0)return 1;double d=sqrt(s);Aj[j]=d;
  for(int i=j+1;i<n;i++){double*Ai=A+i*N;double t=Ai[j];for(int k=0;k<j;k++)t-=Ai[k]*Aj[k];Ai[j]=t/d;}}return 0;}
static void solve(const double*L,int n,double*b){for(int i=0;i<n;i++){double t=b[i];const double*l=L+i*N;for(int k=0;k<i;k++)t-=l[k]*b[k];b[i]=t/l[i];}
  for(int i=n-1;i>=0;i--){double t=b[i]/L[i*N+i];b[i]=t;const double*l=L+i*N;for(int k=0;k<i;k++)b[k]-=l[k]*t;}}
// K n x n (stride N); y 0/1; lam=1/C ; a (n), *b warm start
static void fit(const double*K,int n,const double*y,double lam,double*a,double*b){
  static __thread double B[N*N];double f[N],sw[N],z[N],u[N],v[N];double old=1e300;
  for(int it=0;it<40;it++){
    for(int i=0;i<n;i++){double s=*b;const double*k=K+i*N;for(int j=0;j<n;j++)s+=k[j]*a[j];f[i]=s;}
    double obj=0;for(int i=0;i<n;i++){obj+=log1p(exp(-fabs(f[i])))+(f[i]>0?f[i]:0)-y[i]*f[i]+.5*lam*a[i]*(f[i]-*b);
      double p=1/(1+exp(-f[i])),w=p*(1-p);if(w<1e-10)w=1e-10;sw[i]=sqrt(w);z[i]=f[i]+(y[i]-p)/w;}
    if(fabs(old-obj)<1e-7*(fabs(obj)+1e-3))break;old=obj;
    for(int i=0;i<n;i++){double*r=B+i*N;const double*k=K+i*N;for(int j=0;j<=i;j++)r[j]=sw[i]*sw[j]*k[j]/lam;r[i]+=1;}
    if(chol(B,n))break;
    for(int i=0;i<n;i++){u[i]=sw[i];v[i]=sw[i]*z[i];}
    solve(B,n,u);solve(B,n,v);double su=0,sv=0;for(int i=0;i<n;i++){su+=sw[i]*u[i];sv+=sw[i]*v[i];}
    double nb=sv/su;for(int i=0;i<n;i++)a[i]=sw[i]*(v[i]-nb*u[i])/lam;*b=nb;}
}
static unsigned long long S;static unsigned rnd(void){S^=S<<13;S^=S>>7;S^=S<<17;return(unsigned)(S>>32);}
// K: folds x n x n float ; fold[n] ; Y: m x n ; out: m x n decision values ; chosen m x folds
void run(const float*K,int n,const int*fold,int nf,const double*Y,int m,const double*Cs,int nc,unsigned long long seed,double*out,int*chosen,int bygroup){
  static double A[N*N],Ki[N*N];int tr[N],in[N],inn[N];
  for(int q=0;q<m;q++){const double*y=Y+q*n;S=seed*2654435761ULL+q*97ULL+1;for(int k=0;k<10;k++)rnd();
   for(int k=0;k<nf;k++){int nt=0;for(int i=0;i<n;i++)if(fold[i]!=k)tr[nt++]=i;const float*Kk=K+(size_t)k*n*n;
    // inner stratified 5-fold
    if(!bygroup)for(int c=0;c<2;c++){int g[N],ng=0;for(int i=0;i<nt;i++)if((y[tr[i]]>.5)==c)g[ng++]=i;for(int i=ng-1;i>0;i--){int j=rnd()%(i+1);int t=g[i];g[i]=g[j];g[j]=t;}for(int i=0;i<ng;i++)in[g[i]]=i%5;}
    if(bygroup)for(int i=0;i<nt;i++){int g=fold[tr[i]];in[i]=g>k?g-1:g;}
    double loss[16]={0};
    for(int h=0;h<(bygroup?nf-1:5);h++){int ni=0;for(int i=0;i<nt;i++)if(in[i]!=h)inn[ni++]=i;double yi[N],a[N]={0},b=0;
      for(int i=0;i<ni;i++){yi[i]=y[tr[inn[i]]];const float*r=Kk+(size_t)tr[inn[i]]*n;for(int j=0;j<ni;j++)Ki[i*N+j]=r[tr[inn[j]]];}
      for(int c=0;c<nc;c++){fit(Ki,ni,yi,1/Cs[c],a,&b);
        for(int i=0;i<nt;i++)if(in[i]==h){double f=b;const float*r=Kk+(size_t)tr[i]*n;for(int j=0;j<ni;j++)f+=r[tr[inn[j]]]*a[j];double yy=y[tr[i]];loss[c]+=log1p(exp(-fabs(f)))+(f>0?f:0)-yy*f;}}}
    int bc=0;for(int c=1;c<nc;c++)if(loss[c]<loss[bc])bc=c;chosen[q*nf+k]=bc;
    double yt[N],a[N]={0},b=0;for(int i=0;i<nt;i++){yt[i]=y[tr[i]];const float*r=Kk+(size_t)tr[i]*n;for(int j=0;j<nt;j++)A[i*N+j]=r[tr[j]];}
    for(int c=0;c<=bc;c++)fit(A,nt,yt,1/Cs[c],a,&b);
    for(int i=0;i<n;i++)if(fold[i]==k){double f=b;const float*r=Kk+(size_t)i*n;for(int j=0;j<nt;j++)f+=r[tr[j]]*a[j];out[q*n+i]=f;}}}
}
