struct Parameters {
    clip: mat4x4f, inv_clip: mat4x4f,
    right: vec4f, up: vec4f, sun_dir: vec4f, sun: vec4f, ambient: vec4f,
    birth: vec4u, origin: vec4f, extent: vec4f, velocity: vec4f, spread: vec4f,
    gravity: vec4f, motion: vec4f, radius: vec4f, color: array<vec4f,3>,
    // Nearest point lights: xyz position and w range, then rgb = colour * candela / pi * exposure.
    light_pos: array<vec4f,3>, light_col: array<vec4f,3>,
    // Self-shadow grid: xyz centre and w half size (0 = off).
    volume: vec4f,
    // x opacity gain, y light count, z ambient occlusion strength.
    shadow: vec4f,
    // rgb scatter tint, w forward scatter share.
    scatter: vec4f,
    // Flipbook: x grid, y frames, z motion strength, w enabled.
    flip: vec4f,
    // x heat haze strength as a fraction of image height, y haze scroll speed.
    fx: vec4f,
}
struct Particle { pos_age: vec4f, vel_life: vec4f }
@group(0) @binding(0) var<uniform> p: Parameters;
@group(0) @binding(1) var depth: texture_depth_2d;
@group(0) @binding(2) var<storage, read_write> pool: array<Particle>;
@group(0) @binding(3) var atlas: texture_2d<f32>;
@group(0) @binding(4) var atlas_sampler: sampler;
@group(0) @binding(5) var<storage, read_write> density: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> lit_w: array<vec4f>;
@group(0) @binding(7) var<storage, read> lit_r: array<vec4f>;

const GRID = 32u;
const FIXED = 1024.;

fn hash(x: u32) -> u32 {
    var v = (x ^ (x >> 16u))*0x7feb352du;
    v = (v ^ (v >> 15u))*0x846ca68bu;
    return v ^ (v >> 16u);
}
fn rand(x: u32) -> f32 { return f32(hash(x) >> 8u)*(1.0/16777216.0); }
fn rand3(x: u32) -> vec3f { return vec3f(rand(x),rand(x+1u),rand(x+2u))*2.-1.; }
fn world(pixel: vec2i, z: f32) -> vec3f {
    let uv = (vec2f(pixel)+0.5)/vec2f(textureDimensions(depth));
    let h = p.inv_clip*vec4f(uv*vec2f(2.,-2.)+vec2f(-1.,1.),z,1.);
    return h.xyz/h.w;
}
fn curl(q: vec3f) -> vec3f {
    // Curl of (sin(y)cos(z), sin(z)cos(x), sin(x)cos(y)).
    return -sin(q)*sin(q.yzx)-cos(q.zxy)*cos(q);
}
@compute @workgroup_size(128)
fn simulate(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    let n = arrayLength(&pool);
    if i >= n {return;}
    let offset = (i+n-p.birth.x)%n;
    var a = pool[i];
    if offset < p.birth.y {
        let seed = hash((p.birth.z+offset)^p.birth.w);
        var v = p.velocity.xyz + rand3(seed+3u)*p.spread.xyz;
        if p.motion.w > 0. {
            let d = rand3(seed+9u);
            v += normalize(d+vec3f(0.0001,0.,0.))*p.motion.w*(0.35+0.65*rand(seed+12u));
        }
        a.pos_age = vec4f(p.origin.xyz + rand3(seed)*p.extent.xyz,0.);
        a.vel_life = vec4f(v, mix(p.extent.w,p.velocity.w,rand(seed+6u)));
    }
    if a.pos_age.w >= a.vel_life.w {return;}
    let dt = p.origin.w;
    var v = (a.vel_life.xyz + dt*(p.gravity.xyz+p.motion.x*curl(2.*a.pos_age.xyz+p.motion.y*0.35)))/(1.+dt*p.gravity.w);
    var pos = a.pos_age.xyz + dt*v;
    if p.spread.w > 0. {
        let h = p.clip*vec4f(pos,1.);
        let ndc = h.xyz/h.w;
        let size = vec2i(textureDimensions(depth));
        let pixel = vec2i((ndc.xy*vec2f(0.5,-0.5)+0.5)*vec2f(size));
        if h.w>0. && all(pixel>=vec2i(0)) && all(pixel<size-1) {
            let z = textureLoad(depth,pixel,0);
            if z > ndc.z {
                let surface = world(pixel,z);
                let px = pixel+vec2i(1,0);
                let py = pixel+vec2i(0,1);
                let normal = normalize(cross(world(py,textureLoad(depth,py,0))-surface,world(px,textureLoad(depth,px,0))-surface));
                let dist = dot(pos-surface,normal);
                let speed = dot(v,normal);
                if speed<0. && dist<0. && dist> -length(dt*v)-0.02 {
                    pos -= normal*(dist-0.002);
                    v -= (1.+p.spread.w)*speed*normal;
                }
            }
        }
    }
    pool[i] = Particle(vec4f(pos,a.pos_age.w+dt),vec4f(v,a.vel_life.w));
}

// ---- Self-shadow grid -------------------------------------------------------------------
// Three compute steps: clear, add every particle's extinction, then march from each cell
// toward the sun, the nearest light and the sky. Billboards read the result per fragment.
fn cell_size() -> f32 { return 2.*p.volume.w/f32(GRID); }
fn grid_min() -> vec3f { return p.volume.xyz-p.volume.w; }
fn cell_index(c: vec3i) -> u32 { return u32(c.x)+GRID*(u32(c.y)+GRID*u32(c.z)); }
fn inside(c: vec3i) -> bool { return all(c>=vec3i(0)) && all(c<vec3i(i32(GRID))); }

@compute @workgroup_size(64)
fn vol_clear(@builtin(global_invocation_id) id: vec3u) {
    if id.x < GRID*GRID*GRID {atomicStore(&density[id.x],0u);}
}

@compute @workgroup_size(128)
fn vol_splat(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= arrayLength(&pool) {return;}
    let a = pool[i];
    if a.pos_age.w >= a.vel_life.w {return;}
    let t = clamp(a.pos_age.w/max(a.vel_life.w,0.0001),0.,1.)*2.;
    let k = u32(t>=1.);
    let r = mix(p.radius[k],p.radius[k+1u],t-f32(k));
    let alpha = mix(p.color[k].a,p.color[k+1u].a,t-f32(k));
    let cs = cell_size();
    let reff = min(max(r,cs*0.75),cs*3.);
    // Peak extinction so a line through the centre has optical depth alpha * gain.
    let peak = alpha*p.shadow.x*0.9375/reff;
    let g = (a.pos_age.xyz-grid_min())/cs;
    let base = vec3i(floor(g));
    let reach = i32(ceil(reff/cs));
    for (var z=-reach; z<=reach; z++) {
        for (var y=-reach; y<=reach; y++) {
            for (var x=-reach; x<=reach; x++) {
                let c = base+vec3i(x,y,z);
                if !inside(c) {continue;}
                let d = length((vec3f(c)+0.5-g)*cs)/reff;
                if d < 1. {
                    let w = 1.-d*d;
                    atomicAdd(&density[cell_index(c)],u32(peak*w*w*FIXED+0.5));
                }
            }
        }
    }
}

fn extinction(c: vec3i) -> f32 {
    if !inside(c) {return 0.;}
    return f32(atomicLoad(&density[cell_index(c)]))/FIXED;
}
fn extinction_at(pos: vec3f) -> f32 {
    let g = (pos-grid_min())/cell_size()-0.5;
    let b = vec3i(floor(g));
    let f = fract(g);
    let x00 = mix(extinction(b),extinction(b+vec3i(1,0,0)),f.x);
    let x10 = mix(extinction(b+vec3i(0,1,0)),extinction(b+vec3i(1,1,0)),f.x);
    let x01 = mix(extinction(b+vec3i(0,0,1)),extinction(b+vec3i(1,0,1)),f.x);
    let x11 = mix(extinction(b+vec3i(0,1,1)),extinction(b+vec3i(1,1,1)),f.x);
    return mix(mix(x00,x10,f.y),mix(x01,x11,f.y),f.z);
}
// Transmittance with three octaves of multiple scattering, so thick smoke is dark but not black.
fn transmit(tau: f32) -> f32 {
    return (exp(-tau)+0.6*exp(-0.4*tau)+0.36*exp(-0.16*tau)+0.216*exp(-0.064*tau))/2.176;
}
fn march(start: vec3f, dir: vec3f) -> f32 {
    let cs = cell_size();
    let stride = cs*1.7;
    var tau = 0.;
    var pos = start;
    for (var s=0; s<16; s++) {
        pos += dir*stride;
        tau += extinction_at(pos)*stride;
    }
    return transmit(tau);
}
@compute @workgroup_size(64)
fn vol_march(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= GRID*GRID*GRID {return;}
    let c = vec3i(i32(i%GRID),i32((i/GRID)%GRID),i32(i/(GRID*GRID)));
    let cs = cell_size();
    let centre = grid_min()+(vec3f(c)+0.5)*cs;
    let own = f32(atomicLoad(&density[i]))/FIXED*cs*0.5;
    var sun = 1.;
    if dot(p.sun.rgb,vec3f(1.)) > 0. {sun = march(centre,p.sun_dir.xyz)*exp(-own);}
    var key = 1.;
    if p.shadow.y > 0.5 {
        let to = p.light_pos[0].xyz-centre;
        key = march(centre,to/max(length(to),0.0001))*exp(-own);
    }
    let sky = march(centre,normalize(vec3f(0.25,1.,0.15)))*exp(-own);
    lit_w[i] = vec4f(sun,key,sky,own);
}

fn light_at(pos: vec3f) -> vec4f {
    if p.volume.w <= 0. {return vec4f(1.,1.,1.,0.);}
    let g = (pos-grid_min())/cell_size()-0.5;
    let b = vec3i(floor(g));
    let f = fract(g);
    let hi = vec3i(i32(GRID)-1);
    let at = vec3i(0);
    let c000 = lit_r[cell_index(clamp(b,at,hi))];
    let c100 = lit_r[cell_index(clamp(b+vec3i(1,0,0),at,hi))];
    let c010 = lit_r[cell_index(clamp(b+vec3i(0,1,0),at,hi))];
    let c110 = lit_r[cell_index(clamp(b+vec3i(1,1,0),at,hi))];
    let c001 = lit_r[cell_index(clamp(b+vec3i(0,0,1),at,hi))];
    let c101 = lit_r[cell_index(clamp(b+vec3i(1,0,1),at,hi))];
    let c011 = lit_r[cell_index(clamp(b+vec3i(0,1,1),at,hi))];
    let c111 = lit_r[cell_index(clamp(b+vec3i(1,1,1),at,hi))];
    return mix(mix(mix(c000,c100,f.x),mix(c010,c110,f.x),f.y),mix(mix(c001,c101,f.x),mix(c011,c111,f.x),f.y),f.z);
}

// ---- Drawing ----------------------------------------------------------------------------
struct Out {
    @builtin(position) clip: vec4f, @location(0) uv: vec2f,
    @location(1) color: vec4f, @location(2) phase: f32, @location(3) radius: f32,
    @location(4) center: vec3f, @location(5) life: f32, @location(6) rnd: f32,
}
fn sprite(i:u32, pos:vec4f, vel:vec4f, corner:vec2f) -> Out {
    let t = clamp(pos.w/max(vel.w,0.0001),0.,1.)*2.;
    let k = u32(t>=1.);
    let radius = mix(p.radius[k],p.radius[k+1u],t-f32(k));
    let rnd = rand(bitcast<u32>(vel.w));
    var turned = corner;
    if p.flip.w > 1.5 {
        // Round blast sprites roll at random so no two clouds repeat.
        let a = rnd*6.2832+pos.w*(rnd-0.5)*1.4;
        turned = vec2f(cos(a)*corner.x-sin(a)*corner.y,sin(a)*corner.x+cos(a)*corner.y);
    }
    var delta = radius*(p.right.xyz*turned.x+p.up.xyz*turned.y);
    if p.radius.w > 0. {
        let v = vec2f(dot(vel.xyz,p.right.xyz),dot(vel.xyz,p.up.xyz));
        let axis = v/max(length(v),0.0001);
        let uv = (radius+p.radius.w*length(v))*corner.y*axis + radius*corner.x*vec2f(-axis.y,axis.x);
        delta = p.right.xyz*uv.x+p.up.xyz*uv.y;
    }
    var h = p.clip*vec4f(pos.xyz + delta,1.);
    if pos.w>=vel.w { h=vec4f(2.,2.,2.,1.); }
    return Out(h,corner,mix(p.color[k],p.color[k+1u],t-f32(k)),rnd*32.+pos.w*0.8,radius,
        pos.xyz,clamp(pos.w/max(vel.w,0.0001),0.,1.),rnd);
}
@vertex fn billboard(@builtin(vertex_index) v:u32,@builtin(instance_index) i:u32,@location(0) pos:vec4f,@location(1) vel:vec4f)->Out {
    let corners=array<vec2f,6>(vec2f(-1,-1),vec2f(1,-1),vec2f(1,1),vec2f(-1,-1),vec2f(1,1),vec2f(-1,1));
    return sprite(i,pos,vel,corners[v]);
}
@vertex fn point(@builtin(instance_index) i:u32,@location(0) pos:vec4f,@location(1) vel:vec4f)->Out {
    return sprite(i,pos,vel,vec2f(0.));
}
@fragment fn point_color(s:Out)->@location(0) vec4f {
    if textureLoad(depth,vec2i(s.clip.xy),0)>s.clip.z {discard;}
    return vec4f(s.color.rgb*s.color.a,0.);
}
fn noise(q:vec2f)->f32 {
    let cell=vec2u(vec2i(floor(q)));
    let a=cell.x*1973u+cell.y*9277u;
    let f=smoothstep(vec2f(0.),vec2f(1.),fract(q));
    return mix(mix(rand(a),rand(a+1973u),f.x),mix(rand(a+9277u),rand(a+11250u),f.x),f.y);
}
fn noise3(q:vec3f)->f32 {
    let cell=vec3u(vec3i(floor(q)));
    let a=cell.x*1973u+cell.y*9277u+cell.z*26699u;
    let f=smoothstep(vec3f(0.),vec3f(1.),fract(q));
    let x00=mix(rand(a),rand(a+1973u),f.x);
    let x10=mix(rand(a+9277u),rand(a+11250u),f.x);
    let x01=mix(rand(a+26699u),rand(a+28672u),f.x);
    let x11=mix(rand(a+35976u),rand(a+37949u),f.x);
    return mix(mix(x00,x10,f.y),mix(x01,x11,f.y),f.z);
}

// Flame colour from heat: dull red, orange, yellow, then white-hot. Linear HDR.
fn flame_ramp(h:f32)->vec3f {
    let a=vec3f(0.30,0.015,0.0);
    let b=vec3f(1.7,0.34,0.03);
    let c=vec3f(3.4,1.45,0.22);
    let d=vec3f(5.2,3.9,1.9);
    if h<0.34 {return mix(a,b,h/0.34);}
    if h<0.7 {return mix(b,c,(h-0.34)/0.36);}
    return mix(c,d,min((h-0.7)/0.3,1.));
}
// Two neighbouring frames, each warped toward the other along the stored motion vectors.
fn flip_sample(s:Out)->vec2f {
    let cols=p.flip.x;
    let frames=p.flip.y;
    var u=s.uv*0.5+0.5;
    if fract(s.rnd*7.3)>0.5 {u.x=1.-u.x;}
    u.y=0.5-s.uv.y*0.5;
    let cell=f32(textureDimensions(atlas).x)/cols;
    let margin=vec2f(0.5/cell);
    let ff=clamp(s.life,0.,0.9999)*(frames-1.);
    let f0=floor(ff);
    let t=ff-f0;
    let f1=min(f0+1.,frames-1.);
    let range=0.08*p.flip.z;
    let at=vec2f(f0%cols,floor(f0/cols));
    let bt=vec2f(f1%cols,floor(f1/cols));
    let u0=clamp(u,margin,1.-margin);
    let texel0=textureSampleLevel(atlas,atlas_sampler,(at+u0)/cols,0.);
    var flow=(texel0.ba*2.-1.)*range;
    if fract(s.rnd*7.3)>0.5 {flow.x=-flow.x;}
    let ua=clamp(u-flow*t,margin,1.-margin);
    let ub=clamp(u+flow*(1.-t),margin,1.-margin);
    let a=textureSampleLevel(atlas,atlas_sampler,(at+ua)/cols,0.);
    let b=textureSampleLevel(atlas,atlas_sampler,(bt+ub)/cols,0.);
    return mix(a.rg,b.rg,t);
}

// Henyey-Greenstein relative to isotropic, so 1 means no preference.
fn hg(c:f32,g:f32)->f32 { return (1.-g*g)/pow(max(1.+g*g-2.*g*c,0.0001),1.5); }
fn phase(c:f32)->f32 { return 0.65*hg(c,0.45)+0.35*hg(c,-0.15); }

@fragment fn shade(s:Out)->@location(0) vec4f {
    let pix=vec2i(s.clip.xy);
    let z=textureLoad(depth,pix,0);
    if z>s.clip.z {discard;}
    let edge=max(0.,1.-dot(s.uv,s.uv));
    var heat=0.;
    var alpha=0.;
    if p.flip.w>0. {
        let f=flip_sample(s);
        heat=f.x;
        alpha=s.color.a*f.y*min(1.,edge*3.);
    } else {
        let q=s.uv*2.7 + s.phase;
        let dens=noise(q)*0.62+noise(q*2.12)*0.28+noise(q*4.41)*0.1;
        alpha=s.color.a*edge*edge*smoothstep(0.12,0.82,dens);
    }
    if z>0. {alpha*=clamp(distance(world(pix,z),world(pix,s.clip.z))/max(s.radius,0.001),0.,1.);}
    if p.motion.z>0.5 {
        var rgb=s.color.rgb;
        if p.flip.w>0. {rgb=flame_ramp(heat)*s.color.rgb;}
        return vec4f(alpha*rgb,0.);
    }
    let back=cross(p.right.xyz,p.up.xyz);
    let normal=normalize(p.right.xyz*s.uv.x+p.up.xyz*s.uv.y+back*sqrt(edge));
    let spot=s.center+normal*s.radius*0.5;
    let lit=light_at(spot);
    let view=-back;
    let fwd=p.scatter.w;
    var light=vec3f(0.);
    let sun_diff=0.3+0.7*max(0.,dot(normal,p.sun_dir.xyz));
    light+=p.sun.rgb*lit.x*mix(sun_diff,phase(dot(p.sun_dir.xyz,view))*0.45,fwd);
    for (var i=0u; i<u32(p.shadow.y); i++) {
        let d=p.light_pos[i].xyz-spot;
        let dist2=dot(d,d);
        let dir=d*inverseSqrt(max(dist2,0.0001));
        let reach=clamp(1.-pow(sqrt(dist2)/max(p.light_pos[i].w,0.1),4.),0.,1.);
        let atten=reach*reach/(dist2+0.09);
        var shadow=1.;
        if i==0u {shadow=lit.y;}
        let diff=0.3+0.7*max(0.,dot(normal,dir));
        light+=p.light_col[i].rgb*atten*shadow*mix(diff,phase(dot(dir,view))*0.45,fwd);
    }
    var sky=1.;
    if p.volume.w>0. {sky=mix(0.6,1.,normal.y*0.5+0.5)*mix(1.,lit.z,p.shadow.z);}
    light+=p.ambient.rgb*sky;
    return vec4f(alpha*s.color.rgb*p.scatter.rgb*light,alpha);
}

// Heat haze: writes a screen offset, in fractions of the image height, that a later pass uses to
// bend the picture behind it.
@fragment fn haze(s:Out)->@location(0) vec2f {
    if textureLoad(depth,vec2i(s.clip.xy),0)>s.clip.z {discard;}
    let edge=max(0.,1.-dot(s.uv,s.uv));
    let wp=s.center+(p.right.xyz*s.uv.x+p.up.xyz*s.uv.y)*s.radius;
    let scroll=vec3f(0.,-p.motion.y*p.fx.y,0.);
    let n=vec2f(noise3(wp*5.5+scroll+s.phase),noise3(wp*5.5+scroll+vec3f(31.4,7.7,-12.9)+s.phase))*2.-1.;
    let amp=s.color.a*edge*edge*p.fx.x;
    let size=vec2f(textureDimensions(depth));
    return vec2f(n.x*size.y/size.x,n.y)*amp;
}
