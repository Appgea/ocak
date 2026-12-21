struct Particle { pos_age: vec4f, vel_life: vec4f }
struct Stage { width:u32, stride:u32 }
@group(0) @binding(0) var<uniform> clip:mat4x4f;
@group(0) @binding(1) var<storage,read> particles:array<Particle>;
@group(0) @binding(2) var<storage,read_write> keys:array<vec2u>;
@group(0) @binding(3) var<uniform> stage:Stage;
@group(0) @binding(4) var<storage,read_write> ordered:array<Particle>;
var<workgroup> tile:array<vec2u,128>;

fn less(a:vec2u,b:vec2u)->bool {return a.x<b.x || (a.x==b.x && a.y<b.y);}
@compute @workgroup_size(128)
fn initial(@builtin(global_invocation_id) global:vec3u,@builtin(local_invocation_index) lane:u32) {
    let i=global.x;
    var key=vec2u(0xffffffffu,i);
    if i<arrayLength(&particles) {
        let v=particles[i];
        let h=clip*vec4f(v.pos_age.xyz,1.);
        if h.w>0. && v.pos_age.w<v.vel_life.w {
            key.x=bitcast<u32>(clamp(h.z/h.w,0.,1.));
        }
    }
    tile[lane]=key;
    workgroupBarrier();
    for(var width=2u;width<=128u;width*=2u) {
        for(var stride=width/2u;stride>0u;stride/=2u) {
            let other=lane^stride;
            if lane<other {
                let a=tile[lane];let b=tile[other];
                if less(b,a)==((i&width)==0u) {tile[lane]=b;tile[other]=a;}
            }
            workgroupBarrier();
        }
    }
    keys[i]=tile[lane];
}
@compute @workgroup_size(128)
fn merge(@builtin(global_invocation_id) id:vec3u) {
    let i=id.x;
    let j=i^stage.stride;
    if i>=j {return;}
    let a=keys[i];let b=keys[j];
    if less(b,a)==((i&stage.width)==0u) {keys[i]=b;keys[j]=a;}
}
@compute @workgroup_size(128)
fn gather(@builtin(global_invocation_id) id:vec3u) {
    if id.x < arrayLength(&ordered) {ordered[id.x]=particles[keys[id.x].y];}
}
