// 在入射潘勒韦–古尔斯特兰德坐标中，观察者沿径向自由落体（M=1）。
// 由球对称性，每条光线在其轨道平面内满足 u''=3u²−u。
inline Path infallDirection(Params p, float nr, float east, float north) {
    Path ray = {};
    float r0=p.radius, flow=sqrt(2.f/r0);
    float perp=sqrt(east*east+north*north), h=r0*perp, E=1.f+flow*nr;
    ray.skyEnergy=E;
    // 起点在盘面上方 12 度，视线方向可独立调节。
    const float sl=.20791169f, cl=.97814760f;
    V4 start=rayVector(cl,0,sl,0);
    if (perp<1.e-6f) {
        if (flow+nr>0 && E>0) {ray.sky=start;ray.sky[3]=1;}
        else ray.sky[3]=-1;
        return ray;
    }
    V4 tangent=rayVector(-sl*north/perp,east/perp,cl*north/perp,0);
    float u=1.f/r0, v=-(flow+nr)/h, phi=0, delay=0;
    float L=-r0*cl*east;
    // 轨道平面 z(φ) = cos(φ)*sl + sin(φ)*tz = A*sin(ψ_0 − φ) 的赤道交点精确位于等差相位 ψ_k = ψ_0 + kπ。
    float tz=tangent[2], invAmp=1.f/sqrt(sl*sl+tz*tz);
    ray.diskNormalMomentum=h/invAmp;
    float c0=-tz*invAmp, s0=sl*invAmp;
    float nextCross=atan2(sl,-tz);
    float nx0=c0*cl+s0*tangent[0], ny0=s0*tangent[1];
    int crossings=0, hits=0;
    for (int i=0;i<576;i++) {
        // 接近径向的光线采用较短步长，以分辨盘面交点。
        float step=fmin(.045f,.12f*fmax(.05f,u)/fmax(.001f,fabs(v)));
        float k1=u*(3*u-1), u2=u+.5f*step*v, v2=v+.5f*step*k1;
        float k2=u2*(3*u2-1), u3=u+.5f*step*v2, v3=v+.5f*step*k2;
        float k3=u3*(3*u3-1), u4=u+step*v3, v4=v+step*k3;
        float un=u+step*(v+2*v2+2*v3+v4)/6.f;
        float vn=v+step*(k1+2*k2+2*k3+u4*(3*u4-1))/6.f;
        float next=phi+step;
        float um=fmax(.0001f,.5f*(u+un)), w=sqrt(2*um);
        float denominator=E-w*h*.5f*(vn+v);
        float dDelay=denominator>.0001f ? step*(E*E+w*w*h*h*um*um)/(denominator*h*um*um) : 0.f;
        if (next>=nextCross) {
            float f=(nextCross-phi)/step;
            nextCross+=3.14159265f;
            crossings++;
            float ur=u+f*(un-u);
            if (ur>1.f/58.f && ur<1.f/6.f) {
                float r=1.f/ur;
                float signK=(crossings&1) ? 1.f : -1.f;
                float g=sqrt(1.f-3.f/r)/fmax(.0001f,E-L/(r*sqrt(r)));
                V4 hit=rayVector(r,atan2(signK*ny0,signK*nx0),delay+f*dDelay,g);
                if (hits==0) {ray.first=hit;ray.firstOrder=crossings-1;}
                else if (hits==1 || (ray.second[0]>42.f && r<ray.second[0])) {ray.second=hit;ray.secondOrder=crossings-1;}
                hits++;
                if (r<=34) break;
            }
        }
        if (un<=0) {
            if (E>0) {
                float angle=phi+step*u/(u-un);
                ray.sky=cos(angle)*start+sin(angle)*tangent;ray.sky[3]=float(crossings+1);
                return ray;
            }
            break;
        }
        if ((v>0 && un>=.5f) || (E<=0 && un<=.5f)) break;
        delay+=dDelay;
        u=un;v=vn;phi=next;
    }
    ray.sky[3]=-float(crossings+1);
    return ray;
}

inline Path infallRay(Params p, float px, float py) {
    float fx=(px-.5f*p.width)*p.scale*.04f, fy=(.5f*p.height-py)*p.scale*.04f;
    float inv=1.f/sqrt(1.f+fx*fx+fy*fy);
    float cy=cos(p.yaw), sy=sin(p.yaw);
    float nr=(-cy*p.ce+fx*sy+fy*cy*p.se)*inv;
    float east=(sy*p.ce+fx*cy-fy*sy*p.se)*inv, north=(p.se+fy*p.ce)*inv;
    return infallDirection(p,nr,east,north);
}
