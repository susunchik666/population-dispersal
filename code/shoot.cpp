#include <cmath>
struct State {
 double u,v,p,q;
 State add(double h, State b) const {return {u+h*b.u,v+h*b.v,p+h*b.p,q+h*b.q};}
};
extern "C" int shoot(int N,double h,const double *c,double a,double *u,double *v,double *sensitivity){
 // u''=c0+c1*u+c2*u^2+c3*u^3, p=du/da, q=dv/da
 auto rhs=[&](int i,State z){
   const double *b=c+4*i;
   double t=z.u;
   return State{z.v,b[0]+t*(b[1]+t*(b[2]+t*b[3])),z.q,z.p*(b[1]+t*(2*b[2]+3*t*b[3]))};
 };
 for(int it=1;it<=18;it++){
   State z{a,0,1,0};u[0]=a;v[0]=0;
   for(int i=0;i<N;i++){
     State k=rhs(2*i,z),l=rhs(2*i+1,z.add(h/2,k)),m=rhs(2*i+1,z.add(h/2,l)),r=rhs(2*i+2,z.add(h,m));
     z=z.add(h/6,k).add(h/3,l).add(h/3,m).add(h/6,r);
     if(!std::isfinite(z.u)||!std::isfinite(z.v)||!std::isfinite(z.q)||!std::isfinite(z.p)||std::abs(z.u)>6)return -1;
     u[i+1]=z.u;v[i+1]=z.v;
   }
   *sensitivity=z.q;
   if(std::abs(z.q)<1e-13)return -3;
   if(std::abs(z.v)<2e-12 && std::abs(z.v/z.q)<2e-11)return it;
   const double correction=z.v/z.q;
   if(!std::isfinite(correction)||std::abs(correction)>2.0)return -4;
   a-=correction;
 }
 return -2;
}
