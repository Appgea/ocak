struct Parameters {
    clip: mat4x4f, inv_clip: mat4x4f,
    right: vec4f, up: vec4f, sun_dir: vec4f, sun: vec4f, ambient: vec4f,
    birth: vec4u, origin: vec4f, extent: vec4f, velocity: vec4f, spread: vec4f,
    gravity: vec4f, motion: vec4f, radius: vec4f, color: array<vec4f,3>,
}
struct Particle { pos_age: vec4f, vel_life: vec4f }
@group(0) @binding(0) var<uniform> p: Parameters;
@group(0) @binding(1) var depth: texture_depth_2d;
@group(0) @binding(2) var<storage, read_write> pool: array<Particle>;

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
        a.pos_age = vec4f(p.origin.xyz + rand3(seed)*p.extent.xyz,0.);
        a.vel_life = vec4f(p.velocity.xyz + rand3(seed+3u)*p.spread.xyz,
            mix(p.extent.w,p.velocity.w,rand(seed+6u)));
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
struct Out {
    @builtin(position) clip: vec4f, @location(0) uv: vec2f,
    @location(1) color: vec4f, @location(2) phase: f32, @location(3) radius: f32,
}
fn sprite(i:u32, pos:vec4f, vel:vec4f, corner:vec2f) -> Out {
    let t = clamp(pos.w/max(vel.w,0.0001),0.,1.)*2.;
    let k = u32(t>=1.);
    let radius = mix(p.radius[k],p.radius[k+1u],t-f32(k));
    var delta = radius*(p.right.xyz*corner.x+p.up.xyz*corner.y);
    if p.radius.w > 0. {
        let v = vec2f(dot(vel.xyz,p.right.xyz),dot(vel.xyz,p.up.xyz));
        let axis = v/max(length(v),0.0001);
        let uv = (radius+p.radius.w*length(v))*corner.y*axis + radius*corner.x*vec2f(-axis.y,axis.x);
        delta = p.right.xyz*uv.x+p.up.xyz*uv.y;
    }
    var h = p.clip*vec4f(pos.xyz + delta,1.);
    if pos.w>=vel.w { h=vec4f(2.,2.,2.,1.); }
    return Out(h,corner,mix(p.color[k],p.color[k+1u],t-f32(k)),rand(bitcast<u32>(vel.w))*32.+pos.w*0.8,radius);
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
@fragment fn shade(s:Out)->@location(0) vec4f {
    let pix=vec2i(s.clip.xy);
    let z=textureLoad(depth,pix,0);
    if z>s.clip.z {discard;}
    let q=s.uv*2.7 + s.phase;
    let density=noise(q)*0.62+noise(q*2.12)*0.28+noise(q*4.41)*0.1;
    let edge=max(0.,1.-dot(s.uv,s.uv));
    var alpha=s.color.a*edge*edge*smoothstep(0.12,0.82,density);
    if z>0. {alpha*=clamp(distance(world(pix,z),world(pix,s.clip.z))/max(s.radius,0.001),0.,1.);}
    let normal=normalize(p.right.xyz*s.uv.x+p.up.xyz*s.uv.y+cross(p.right.xyz,p.up.xyz)*sqrt(edge));
    let light=p.ambient.rgb+p.sun.rgb*(0.2+0.8*max(0.,dot(normal,p.sun_dir.xyz)));
    return vec4f(alpha*s.color.rgb*mix(light,vec3f(1.),p.motion.z),alpha*(1.-p.motion.z));
}

