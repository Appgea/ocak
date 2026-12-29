# naga 30.0.2 with one more thing

In SPIR-V every number a shader function called `half_...` works out is marked `RelaxedPrecision`.
A phone chip may then use 16 bits for it, which is twice as fast on an Adreno and leaves room for more dots at once.
WGSL has no word for this, and `f16` is not on every phone.

Only colours belong in such a function. Directions, places and shine need all bits: work them out outside and hand them in.
Other back ends (Metal, DirectX) are untouched.

Used with `[patch.crates-io] naga = { git = "https://github.com/Appgea/ocak", rev = "..." }` in whatever builds an Android app.
A newer wgpu needs this change again on its own naga.
