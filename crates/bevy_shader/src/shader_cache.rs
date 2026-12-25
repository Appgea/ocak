use crate::shader::*;
use alloc::borrow::Cow;
use alloc::collections::{BTreeMap, BTreeSet};
use bevy_asset::AssetId;
use bevy_platform::collections::{HashMap, HashSet};
use bevy_platform::sync::{Arc, Mutex, MutexGuard, OnceLock, Weak};
use core::hash::Hash;
use thiserror::Error;
use tracing::debug;
use tracing::warn;

pub(crate) fn wesl_module_path(import_path: &ShaderImport) -> Option<wesl::syntax::ModulePath> {
    match import_path {
        ShaderImport::Custom(name) => {
            let mut segments = name.split("::");
            let package = segments.next().filter(|s| !s.is_empty())?;
            let components = segments
                .map(|s| (!s.is_empty()).then(|| s.to_string()))
                .collect::<Option<Vec<_>>>()?;
            Some(wesl::syntax::ModulePath {
                origin: wesl::syntax::PathOrigin::Package(package.to_string()),
                components,
            })
        }
        // `ModulePath::from_path` would strip anything after a `.` as an extension.
        ShaderImport::AssetPath(path) => {
            let components: Vec<String> = path
                .split('/')
                .filter(|component| !component.is_empty())
                .map(str::to_string)
                .collect();
            (!components.is_empty()).then_some(wesl::syntax::ModulePath {
                origin: wesl::syntax::PathOrigin::Absolute,
                components,
            })
        }
    }
}

fn is_module_not_found(error: &wesl::Error) -> bool {
    match error {
        wesl::Error::ResolveError(wesl::error::ResolveError::ModuleNotFound(..))
        | wesl::Error::ImportError(wesl::error::ImportError::ResolveError(
            wesl::error::ResolveError::ModuleNotFound(..),
        )) => true,
        wesl::Error::Error(diagnostic) => is_module_not_found(&diagnostic.error),
        _ => false,
    }
}

/// Fully composed source code of a shader module, with all shader defs applied.
///
/// This is roughly equivalent to [`wgpu::ShaderSource`](https://docs.rs/wgpu/latest/wgpu/enum.ShaderSource.html),
/// but with less variants and more concrete types instead of [`Cow`].
///
/// This source will be parsed and validated by the renderer.
///
/// Any necessary shader translation (e.g. from WGSL to SPIR-V or vice versa)
/// must be done internally by the renderer.
#[derive(Clone, Debug)]
pub enum ShaderCacheSource<'a> {
    /// SPIR-V module represented as a slice of words.
    SpirV(&'a [u8]),
    /// WGSL module as a string slice.
    Wgsl(String),
}

/// An id of a pipeline, typically in the [`PipelineCache`](https://docs.rs/bevy/latest/bevy/render/render_resource/struct.PipelineCache.html)
/// Typically corresponds to a unique combination of [`Shader`] and [`ShaderDefVal`]s.
pub type CachedPipelineId = usize;

/// What is known about a module. The thread that creates the module keeps this locked meanwhile, so
/// that other threads that need the same module wait for it and do not create it as well.
enum ModuleState<ShaderModule> {
    New,
    /// A shader was missing when these shaders were loaded.
    MissingImport(Weak<Shaders>),
    Created(Arc<ShaderModule>),
}

struct ShaderData<ShaderModule> {
    pipelines: HashSet<CachedPipelineId>,
    modules: HashMap<Defs, Arc<Mutex<ModuleState<ShaderModule>>>>,
    resolved_imports: HashMap<ShaderImport, AssetId<Shader>>,
    dependents: HashSet<AssetId<Shader>>,
    /// The shaders that this one uses, but that no import statement leads to: the code contains
    /// the full path of an item. They become known when the shader is composed.
    used_by_path: HashSet<AssetId<Shader>>,
}

impl<T> Default for ShaderData<T> {
    fn default() -> Self {
        Self {
            pipelines: Default::default(),
            modules: Default::default(),
            resolved_imports: Default::default(),
            dependents: Default::default(),
            used_by_path: Default::default(),
        }
    }
}

/// Shader defs in the form that wesl needs: the flags that are set, and the content of the virtual
/// `constants` module.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
struct Defs {
    flags: BTreeSet<String>,
    constants: BTreeMap<String, String>,
}

impl Defs {
    /// If a name occurs several times, the last shader def counts.
    fn new<'a>(shader_defs: impl IntoIterator<Item = &'a ShaderDefVal>) -> Self {
        let mut defs = Self::default();
        for shader_def in shader_defs {
            let (name, is_set) = match shader_def {
                ShaderDefVal::Bool(name, value) => (name, *value),
                ShaderDefVal::Int(name, _) | ShaderDefVal::UInt(name, _) => {
                    defs.constants
                        .insert(name.to_string(), shader_def.value_as_string());
                    (name, true)
                }
            };
            // Wesl does not distinguish a flag that is not set from one that it does not know.
            if is_set {
                defs.flags.insert(name.to_string());
            } else {
                defs.flags.remove(name.as_ref());
            }
        }
        defs
    }
}

struct LoadedShader {
    shader: Shader,
    /// All words of a Wesl source, collected when they are needed for the first time.
    words: OnceLock<HashSet<Box<str>>>,
}

impl LoadedShader {
    /// Whether the shader def with this name can make a difference to the source.
    fn mentions(&self, shader_def: &str) -> bool {
        let words = self.words.get_or_init(|| {
            let mut words = HashSet::default();
            if let Source::Wesl(source) = &self.shader.source {
                for word in source.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
                    if !words.contains(word) {
                        words.insert(word.into());
                    }
                }
            }
            words
        });
        words.contains(shader_def) || !shader_def.is_ascii()
    }
}

/// The loaded shaders and the ways to find them. A thread that composes a shader keeps the state
/// that it started with, while shaders are added and replaced.
#[derive(Clone, Default)]
struct Shaders {
    loaded: HashMap<AssetId<Shader>, Arc<LoadedShader>>,
    module_path_to_asset_id: HashMap<wesl::syntax::ModulePath, AssetId<Shader>>,
    import_path_shaders: HashMap<ShaderImport, AssetId<Shader>>,
}

impl Shaders {
    /// The given shader, followed by all shaders that import statements lead to from there.
    fn with_imports(&self, id: AssetId<Shader>) -> Vec<AssetId<Shader>> {
        let mut found = Vec::new();
        let mut visited = HashSet::new();
        let mut to_visit = vec![id];
        while let Some(id) = to_visit.pop() {
            if visited.insert(id)
                && let Some(loaded) = self.loaded.get(&id)
            {
                found.push(id);
                let imports = loaded.shader.imports.iter();
                to_visit.extend(imports.filter_map(|import| self.import_path_shaders.get(import)));
            }
        }
        found
    }

    /// Everything that is defined for a shader. `with_imports` is the shader and its imports.
    fn defs(&self, with_imports: &[AssetId<Shader>], shader_defs: &[ShaderDefVal]) -> Defs {
        let mut own_defs = with_imports
            .iter()
            .map(|id| &self.loaded[id].shader.shader_defs);
        let shader = own_defs.next();
        Defs::new(
            own_defs
                .flatten()
                .chain(shader_defs)
                .chain(shader.into_iter().flatten()),
        )
    }

    /// Leaves out what makes no difference to the given shaders, because it is not mentioned
    /// there. Pipelines that differ in nothing else can share a module.
    fn relevant_defs<'a>(
        &self,
        defs: &Defs,
        ids: impl Iterator<Item = &'a AssetId<Shader>>,
    ) -> Defs {
        let loaded: Vec<_> = ids.filter_map(|id| self.loaded.get(id)).collect();
        let is_relevant = |name: &str| loaded.iter().any(|loaded| loaded.mentions(name));
        Defs {
            flags: defs
                .flags
                .iter()
                .filter(|name| is_relevant(name))
                .cloned()
                .collect(),
            constants: defs
                .constants
                .iter()
                .filter(|(name, _)| is_relevant(name))
                .map(|(name, value)| (name.clone(), value.clone()))
                .collect(),
        }
    }

    /// Makes one source of a shader and all that it uses.
    ///
    /// With `explain`, wesl looks for mistakes by itself and can tell where they are. That takes
    /// much longer. Otherwise, it is left to `load_module` to find mistakes.
    fn compose(
        &self,
        module_path: &wesl::syntax::ModulePath,
        defs: &Defs,
        explain: bool,
    ) -> Result<wesl::CompileResult, wesl::Error> {
        let mut options = wesl::CompileOptions {
            imports: true,
            condcomp: true,
            visibility: false,
            // A browser reports mistakes too late for `load_module`.
            validate: explain || cfg!(target_arch = "wasm32"),
            sourcemap: explain,
            ..Default::default()
        };
        for flag in &defs.flags {
            options.features.flags.insert(flag.clone(), true.into());
        }
        let constants_source: String = defs
            .constants
            .iter()
            .map(|(name, value)| format!("const {name} = {value};\n"))
            .collect();
        let resolver = ShaderResolver {
            shaders: self,
            constants_source: &constants_source,
        };
        wesl::compile(module_path, &options, &resolver)
    }

    /// Whether the result of [`Self::compose`] would be the same with the `other` shaders.
    /// `used` are the shaders that are part of the result.
    fn compose_the_same_as(
        &self,
        other: &Self,
        with_imports: &[AssetId<Shader>],
        used: &HashSet<AssetId<Shader>>,
    ) -> bool {
        core::ptr::eq(self, other)
            || with_imports == other.with_imports(with_imports[0])
                && with_imports.iter().chain(used).all(|id| {
                    let (Some(loaded), Some(other_loaded)) =
                        (self.loaded.get(id), other.loaded.get(id))
                    else {
                        return false;
                    };
                    Arc::ptr_eq(loaded, other_loaded)
                        && wesl_module_path(&loaded.shader.import_path).is_none_or(|path| {
                            self.module_path_to_asset_id.get(&path)
                                == other.module_path_to_asset_id.get(&path)
                        })
                })
    }
}

/// A cache for shaders and shader imports, with asset state-tracking for
/// waiting to load shaders until all imports are resolved.
///
/// Threads can share the cache. It takes long to create a module, so only that module is locked
/// meanwhile: other threads can create other modules, and add or replace shaders.
///
/// Note that the `RenderDevice` generic parameter is a means by which
/// to avoid a cyclic dependency with `bevy_render`, while also permitting
/// alternative rendering implementations. The actual processing of the
/// shader source into a usable compiled module is left to the renderer.
pub struct ShaderCache<ShaderModule, RenderDevice> {
    device: RenderDevice,
    load_module: fn(
        &RenderDevice,
        ShaderCacheSource,
        &ValidateShader,
    ) -> Result<ShaderModule, ShaderCacheError>,
    /// Never wait for a module while this is locked.
    state: Mutex<ShaderCacheState<ShaderModule>>,
}

struct ShaderCacheState<ShaderModule> {
    data: HashMap<AssetId<Shader>, ShaderData<ShaderModule>>,
    shaders: Arc<Shaders>,
    waiting_on_import: HashMap<ShaderImport, Vec<AssetId<Shader>>>,
    missing_import_logged: HashSet<AssetId<Shader>>,
}

/// A compile time shader value definition to be inlined into the shader source.
/// Variant tuples contain the name of the definition, and the value.
#[expect(missing_docs, reason = "Enum variants are self-explanatory")]
#[derive(serde::Serialize, serde::Deserialize, Clone, PartialEq, Eq, Debug, Hash)]
pub enum ShaderDefVal {
    Bool(Cow<'static, str>, bool),
    Int(Cow<'static, str>, i32),
    UInt(Cow<'static, str>, u32),
}

impl From<&'static str> for ShaderDefVal {
    fn from(key: &'static str) -> Self {
        ShaderDefVal::Bool(key.into(), true)
    }
}

impl From<String> for ShaderDefVal {
    fn from(key: String) -> Self {
        ShaderDefVal::Bool(key.into(), true)
    }
}

impl ShaderDefVal {
    /// Returns the value of the define as a string.
    pub fn value_as_string(&self) -> String {
        match self {
            ShaderDefVal::Bool(_, def) => def.to_string(),
            ShaderDefVal::Int(_, def) => def.to_string(),
            ShaderDefVal::UInt(_, def) => def.to_string(),
        }
    }
}

impl<ShaderModule> ShaderCacheState<ShaderModule> {
    fn clear(&mut self, id: AssetId<Shader>) -> Vec<CachedPipelineId> {
        let mut shaders_to_clear = vec![id];
        let mut visited = HashSet::new();
        let mut pipelines_to_queue = Vec::new();
        while let Some(handle) = shaders_to_clear.pop() {
            if !visited.insert(handle) {
                continue;
            }
            if let Some(data) = self.data.get_mut(&handle) {
                data.modules.clear();
                pipelines_to_queue.extend(data.pipelines.iter().copied());
                shaders_to_clear.extend(data.dependents.iter().copied());
            }
        }

        pipelines_to_queue
    }
}

impl<ShaderModule, RenderDevice> ShaderCache<ShaderModule, RenderDevice> {
    /// Creates a new [`ShaderCache`] with the given shader module loading
    /// function. `load_module` is responsible for actually compiling shader
    /// source into a module usable by the render device.
    pub fn new(
        device: RenderDevice,
        load_module: fn(
            &RenderDevice,
            ShaderCacheSource,
            &ValidateShader,
        ) -> Result<ShaderModule, ShaderCacheError>,
    ) -> Self {
        Self {
            device,
            load_module,
            state: Mutex::new(ShaderCacheState {
                data: Default::default(),
                shaders: Default::default(),
                waiting_on_import: Default::default(),
                missing_import_logged: Default::default(),
            }),
        }
    }

    fn state(&self) -> MutexGuard<'_, ShaderCacheState<ShaderModule>> {
        self.state.lock().unwrap()
    }

    /// Attempts to retrieve or create a compiled shader module for the given
    /// shader id and shader definitions.
    ///
    /// The provided `pipeline` is tracked so it may later be reported "dirty"
    /// when a shader is removed or replaced.
    ///
    /// Requests share a module if their `shader_defs` differ only in the order, in
    /// redundancies, or in names that neither the shader nor its imports mention.
    pub fn get(
        &self,
        pipeline: CachedPipelineId,
        id: AssetId<Shader>,
        shader_defs: &[ShaderDefVal],
    ) -> Result<Arc<ShaderModule>, ShaderCacheError> {
        loop {
            if let Some(module) = self.try_get(pipeline, id, shader_defs)? {
                return Ok(module);
            }
        }
    }

    /// Returns `None` if it has to be tried again: a shader has been replaced meanwhile, or the
    /// shader uses others that were not known to matter.
    fn try_get(
        &self,
        pipeline: CachedPipelineId,
        id: AssetId<Shader>,
        shader_defs: &[ShaderDefVal],
    ) -> Result<Option<Arc<ShaderModule>>, ShaderCacheError> {
        let (shaders, used_by_path) = {
            let state = &mut *self.state();
            let shader = &state
                .shaders
                .loaded
                .get(&id)
                .ok_or(ShaderCacheError::ShaderNotLoaded(id))?
                .shader;

            let data = state.data.entry(id).or_default();

            // Wesl imports are scanned as both module and item candidates.
            if !matches!(shader.source, Source::Wesl(_)) {
                let n_asset_imports = shader
                    .imports
                    .iter()
                    .filter(|import| matches!(import, ShaderImport::AssetPath(_)))
                    .count();
                let n_resolved_asset_imports = data
                    .resolved_imports
                    .keys()
                    .filter(|import| matches!(import, ShaderImport::AssetPath(_)))
                    .count();
                if n_asset_imports != n_resolved_asset_imports {
                    return Err(ShaderCacheError::ShaderImportNotYetAvailable);
                }
            }

            data.pipelines.insert(pipeline);
            (state.shaders.clone(), data.used_by_path.clone())
        };

        let with_imports = shaders.with_imports(id);
        let all_defs = shaders.defs(&with_imports, shader_defs);
        let defs = shaders.relevant_defs(&all_defs, with_imports.iter().chain(&used_by_path));

        let module = {
            let state = &mut *self.state();
            if !Arc::ptr_eq(&state.shaders, &shaders) {
                return Ok(None);
            }
            let modules = &mut state.data.entry(id).or_default().modules;
            modules
                .entry(defs.clone())
                .or_insert_with(|| Arc::new(Mutex::new(ModuleState::New)))
                .clone()
        };
        let mut module = module.lock().unwrap();
        match &*module {
            ModuleState::Created(module) => {
                // If more shaders are known to matter by now, this may be the wrong module.
                let is_right = self.state().data[&id].used_by_path == used_by_path;
                return Ok(is_right.then(|| module.clone()));
            }
            ModuleState::MissingImport(state) if state.as_ptr() == Arc::as_ptr(&shaders) => {
                return Err(ShaderCacheError::ShaderImportNotYetAvailable);
            }
            _ => {}
        }

        let shader = &shaders.loaded[&id].shader;
        debug!(
            "processing shader {} ({}), with shader defs {:?}",
            id, shader.path, defs
        );
        let mut wesl_path = None;
        let shader_source = match &shader.source {
            Source::SpirV(data) => ShaderCacheSource::SpirV(data.as_ref()),
            Source::Wgsl(source) => ShaderCacheSource::Wgsl(source.to_string()),
            Source::Wesl(_) => {
                let Some(module_path) = wesl_module_path(&shader.import_path) else {
                    return Err(ShaderCacheError::ProcessShaderError(format!(
                        "Wesl shader `{}` has a malformed import path `{:?}`",
                        shader.path, shader.import_path
                    )));
                };
                let composed = match shaders
                    .compose(&module_path, &defs, false)
                    // A shader that is not known to matter yet may need one of the other defs.
                    .or_else(|_| shaders.compose(&module_path, &all_defs, true))
                {
                    Ok(composed) => composed,
                    Err(error) if is_module_not_found(&error) => {
                        if self.state().missing_import_logged.insert(id) {
                            // We use render_plain to avoid rendering ANSI codes
                            // Workaround for: https://github.com/tokio-rs/tracing/issues/3378
                            warn!(
                                "Shader `{}` has an unresolved import:\n{}",
                                shader.path,
                                error.diagnostic().render_plain()
                            );
                        }
                        *module = ModuleState::MissingImport(Arc::downgrade(&shaders));
                        return Err(ShaderCacheError::ShaderImportNotYetAvailable);
                    }
                    Err(error) => {
                        return Err(ShaderCacheError::ProcessShaderError(
                            error.diagnostic().render_plain(),
                        ))
                    }
                };

                let used: HashSet<_> = composed
                    .modules
                    .iter()
                    .filter_map(|module| {
                        let path = canonical_path(&module.path);
                        shaders.module_path_to_asset_id.get(path.as_ref()).copied()
                    })
                    .collect();
                {
                    let state = &mut *self.state();
                    if !shaders.compose_the_same_as(&state.shaders, &with_imports, &used) {
                        return Ok(None);
                    }
                    // From now on, the module is thrown away when one of these is replaced.
                    for used_id in used.iter().filter(|used_id| **used_id != id) {
                        let data = state.data.entry(*used_id).or_default();
                        data.dependents.insert(id);
                    }
                    let data = state.data.entry(id).or_default();
                    data.used_by_path
                        .extend(used.iter().filter(|id| !with_imports.contains(id)));
                }
                if defs
                    != shaders.relevant_defs(
                        &all_defs,
                        with_imports.iter().chain(&used_by_path).chain(&used),
                    )
                {
                    return Ok(None);
                }

                wesl_path = Some(module_path);
                ShaderCacheSource::Wgsl(composed.to_string())
            }
        };

        let created = (self.load_module)(&self.device, shader_source, &shader.validate_shader)
            .map_err(|error| {
                // Wesl can show a mistake in the original source.
                match wesl_path.map(|path| shaders.compose(&path, &all_defs, true)) {
                    Some(Err(error)) => {
                        ShaderCacheError::ProcessShaderError(error.diagnostic().render_plain())
                    }
                    _ => error,
                }
            })?;
        let created = Arc::new(created);
        *module = ModuleState::Created(created.clone());
        Ok(Some(created))
    }

    /// Inserts and possibly replaces a shader at the given asset id.
    ///
    /// Returns a vec of which cached pipelines depended on it
    /// (directly or indirectly via a shader import) and thus must be recompiled.
    pub fn set_shader(&self, id: AssetId<Shader>, shader: Shader) -> Vec<CachedPipelineId> {
        let state = &mut *self.state();
        state.missing_import_logged.clear();
        let mut pipelines_to_queue = state.clear(id);
        let path = &shader.import_path;
        Arc::make_mut(&mut state.shaders)
            .import_path_shaders
            .insert(path.clone(), id);
        if let Some(waiting_shaders) = state.waiting_on_import.get_mut(path) {
            for waiting_shader in waiting_shaders.drain(..) {
                // resolve waiting shader import
                let data = state.data.entry(waiting_shader).or_default();
                data.resolved_imports.insert(path.clone(), id);
                // add waiting shader as dependent of this shader
                let data = state.data.entry(id).or_default();
                data.dependents.insert(waiting_shader);
            }
        }

        for import in shader.imports.iter() {
            if let Some(import_id) = state.shaders.import_path_shaders.get(import).copied() {
                // resolve import because it is currently available
                let data = state.data.entry(id).or_default();
                data.resolved_imports.insert(import.clone(), import_id);
                // add this shader as a dependent of the import
                let data = state.data.entry(import_id).or_default();
                data.dependents.insert(id);
            } else {
                let waiting = state.waiting_on_import.entry(import.clone()).or_default();
                waiting.push(id);
            }
        }

        if let Source::Wesl(_) = shader.source {
            match wesl_module_path(&shader.import_path) {
                Some(module_path) => {
                    let existing = state.shaders.module_path_to_asset_id.get(&module_path);
                    if let Some(existing) = existing.copied()
                        && existing != id
                    {
                        warn!(
                            "Shader module path `{module_path}` was registered to a different \
                            shader, replacing with `{}`",
                            shader.path
                        );
                        pipelines_to_queue.extend(state.clear(existing));
                    }
                    Arc::make_mut(&mut state.shaders)
                        .module_path_to_asset_id
                        .insert(module_path, id);
                }
                None => warn!(
                    "Shader `{}` has a malformed import path `{:?}`",
                    shader.path, shader.import_path
                ),
            }
        }
        let loaded = LoadedShader {
            shader,
            words: OnceLock::new(),
        };
        Arc::make_mut(&mut state.shaders)
            .loaded
            .insert(id, Arc::new(loaded));
        pipelines_to_queue
    }

    /// Removes the shader with the given asset id.
    ///
    /// Returns a vec of which cached pipelines depended on it
    /// (directly or indirectly via a shader import) and thus must be recompiled.
    pub fn remove(&self, id: AssetId<Shader>) -> Vec<CachedPipelineId> {
        let state = &mut *self.state();
        let pipelines_to_queue = state.clear(id);
        let shaders = Arc::make_mut(&mut state.shaders);
        if let Some(loaded) = shaders.loaded.remove(&id) {
            let shader = &loaded.shader;
            if shaders.import_path_shaders.get(&shader.import_path) == Some(&id) {
                shaders.import_path_shaders.remove(&shader.import_path);
            }
            if let Source::Wesl(_) = shader.source
                && let Some(module_path) = wesl_module_path(&shader.import_path)
                && shaders.module_path_to_asset_id.get(&module_path) == Some(&id)
            {
                shaders.module_path_to_asset_id.remove(&module_path);
            }
        }

        pipelines_to_queue
    }
}

/// The path that a module is registered with. Wesl puts the name of the package that uses the
/// module in front, as in `bevy_pbr/bevy_render`.
fn canonical_path(module_path: &wesl::syntax::ModulePath) -> Cow<'_, wesl::syntax::ModulePath> {
    match &module_path.origin {
        wesl::syntax::PathOrigin::Package(package) if package.contains('/') => {
            Cow::Owned(wesl::syntax::ModulePath {
                origin: wesl::syntax::PathOrigin::Package(
                    package.rsplit('/').next().unwrap().to_string(),
                ),
                components: module_path.components.clone(),
            })
        }
        _ => Cow::Borrowed(module_path),
    }
}

/// A Wesl import resolver. Maps module paths to actual Wesl shader source, and the path
/// `constants` to the source of the virtual module of that name.
struct ShaderResolver<'a> {
    shaders: &'a Shaders,
    constants_source: &'a str,
}

impl<'a> wesl::Resolver for ShaderResolver<'a> {
    fn resolve_source(
        &self,
        module_path: &wesl::syntax::ModulePath,
    ) -> Result<Cow<'_, str>, wesl::error::ResolveError> {
        let module_path = canonical_path(module_path);
        if module_path.origin == wesl::syntax::PathOrigin::Package("constants".to_string())
            && module_path.components.is_empty()
        {
            return Ok(Cow::Borrowed(self.constants_source));
        }
        let asset_id = self
            .shaders
            .module_path_to_asset_id
            .get(module_path.as_ref())
            .ok_or_else(|| {
                wesl::error::ResolveError::ModuleNotFound(
                    module_path.clone().into_owned(),
                    "no shader registered for this module path".to_string(),
                )
            })?;

        let loaded = self.shaders.loaded.get(asset_id).ok_or_else(|| {
            wesl::error::ResolveError::ModuleNotFound(
                module_path.clone().into_owned(),
                "shader asset not loaded".to_string(),
            )
        })?;
        Ok(Cow::Borrowed(loaded.shader.source.as_str()))
    }

    fn canonical_path(&self, module_path: &wesl::syntax::ModulePath) -> wesl::syntax::ModulePath {
        canonical_path(module_path).into_owned()
    }

    fn display_name(&self, module_path: &wesl::syntax::ModulePath) -> Option<String> {
        let module_path = canonical_path(module_path);
        let asset_id = self.shaders.module_path_to_asset_id.get(&*module_path)?;
        let loaded = self.shaders.loaded.get(asset_id)?;
        Some(loaded.shader.path.clone())
    }
}

/// Type of error returned by a `PipelineCache` when the creation of a GPU pipeline object failed.
#[expect(missing_docs, reason = "Enum variants are self-explanatory")]
#[derive(Error, Debug)]
pub enum ShaderCacheError {
    #[error(
        "Pipeline could not be compiled because the following shader could not be loaded: {0:?}"
    )]
    ShaderNotLoaded(AssetId<Shader>),
    #[error("Failed to process shader:\n{0}")]
    ProcessShaderError(String),
    #[error("Shader import not yet available.")]
    ShaderImportNotYetAvailable,
    #[error("Could not create shader module: {0}")]
    CreateShaderModule(String),
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_platform::sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Barrier,
    };

    fn test_cache() -> ShaderCache<String, ()> {
        ShaderCache::new((), |_, source, _| match source {
            ShaderCacheSource::Wgsl(wgsl) => Ok(wgsl),
            _ => panic!("expected wgsl output"),
        })
    }

    #[test]
    fn import_resolution() {
        let cache = test_cache();

        let (maths_id, lighting_id, root_id) = set_test_shaders(&cache);

        let compiled = cache
            .get(0, root_id, &[ShaderDefVal::Bool("BRIGHT".into(), true)])
            .unwrap();
        assert!(compiled.contains("fn fragment"));
        assert!(compiled.contains("* 2.0"));
        assert!(compiled.contains("+ 0.1"));

        let (maths, lighting, _) = test_shaders();
        assert!(cache.set_shader(lighting_id, lighting).contains(&0));
        let _ = cache.get(0, root_id, &[ShaderDefVal::Bool("BRIGHT".into(), true)]);
        assert!(cache.set_shader(maths_id, maths).contains(&0));
    }

    #[test]
    fn constants_module() {
        let cache = test_cache();
        let mut shader = Shader::from_wesl(
            r#"
@group(constants::MATERIAL_BIND_GROUP) @binding(0) var<uniform> scale: f32;
var<uniform> batch: array<vec4<f32>, constants::BATCH_SIZE>;

@fragment
fn fragment() -> @location(0) vec4<f32> {
    return vec4<f32>(scale) + batch[0];
}
"#,
            "shaders/constants_user.wesl",
        );
        shader.shader_defs = vec![ShaderDefVal::UInt("BATCH_SIZE".into(), 4)];
        let id = AssetId::Uuid {
            uuid: bevy_asset::uuid::Uuid::from_u128(7),
        };
        cache.set_shader(id, shader);

        let compiled = cache
            .get(
                0,
                id,
                &[ShaderDefVal::UInt("MATERIAL_BIND_GROUP".into(), 2)],
            )
            .unwrap();
        assert!(compiled.contains("= 2;"));
        assert!(compiled.contains("= 4;"));
    }

    #[test]
    fn compile_error_display_names() {
        let cache = test_cache();
        let (maths, _, root) = test_shaders();
        let (maths_id, lighting_id, root_id) = test_ids();
        let broken_lighting = Shader::from_wesl(
            "fn brighten(x: f32) -> f32 { return x + ; }",
            "embedded://bevy_pbr/render/lighting.wesl",
        );
        cache.set_shader(maths_id, maths);
        cache.set_shader(lighting_id, broken_lighting);
        cache.set_shader(root_id, root);

        let error = cache
            .get(0, root_id, &[ShaderDefVal::Bool("BRIGHT".into(), true)])
            .expect_err("syntax error");
        let ShaderCacheError::ProcessShaderError(message) = error else {
            panic!("expected ProcessShaderError, got: {error:?}");
        };
        assert!(message.contains("embedded://bevy_pbr/render/lighting.wesl"));
    }

    #[test]
    fn import_retry() {
        let cache = test_cache();
        let (maths, lighting, root) = test_shaders();
        let (maths_id, lighting_id, root_id) = test_ids();

        cache.set_shader(root_id, root);
        assert!(matches!(
            cache.get(0, root_id, &[]),
            Err(ShaderCacheError::ShaderImportNotYetAvailable)
        ));

        cache.set_shader(lighting_id, lighting);
        cache.set_shader(maths_id, maths);
        cache.get(0, root_id, &[]).unwrap();
    }

    fn test_shaders() -> (Shader, Shader, Shader) {
        let maths = Shader::from_wesl(
            "fn double(x: f32) -> f32 { return x * 2.0; }",
            "embedded://bevy_render/maths.wesl",
        );
        let lighting = Shader::from_wesl(
            "fn brighten(x: f32) -> f32 { return x + 0.1; }",
            "embedded://bevy_pbr/render/lighting.wesl",
        );
        let root = Shader::from_wesl(
            r#"
import bevy_pbr::render::lighting::brighten;

@fragment
fn fragment() -> @location(0) vec4<f32> {
    var value = bevy_render::maths::double(1.0);
    @if(BRIGHT) { value = brighten(value); }
    return vec4<f32>(value);
}
"#,
            "shaders/root.wesl",
        );
        (maths, lighting, root)
    }

    fn test_ids() -> (AssetId<Shader>, AssetId<Shader>, AssetId<Shader>) {
        let id = |n| AssetId::Uuid {
            uuid: bevy_asset::uuid::Uuid::from_u128(n),
        };
        (id(1), id(2), id(3))
    }

    #[test]
    fn library_def_scoping() {
        let cache = test_cache();
        let id = |n| AssetId::Uuid {
            uuid: bevy_asset::uuid::Uuid::from_u128(n),
        };

        let mut lib_a = Shader::from_wesl(
            "var<uniform> batch_a: array<vec4<f32>, constants::BATCH_SIZE>;",
            "embedded://bevy_a/bindings.wesl",
        );
        lib_a.shader_defs = vec![ShaderDefVal::UInt("BATCH_SIZE".into(), 3)];
        let mut lib_b = Shader::from_wesl(
            "var<uniform> batch_b: array<vec4<f32>, constants::BATCH_SIZE>;",
            "embedded://bevy_b/bindings.wesl",
        );
        lib_b.shader_defs = vec![ShaderDefVal::UInt("BATCH_SIZE".into(), 7)];

        let root_a = Shader::from_wesl(
            r#"
import bevy_a::bindings::batch_a;
@fragment
fn fragment() -> @location(0) vec4<f32> { return batch_a[0]; }
"#,
            "shaders/root_a.wesl",
        );
        let root_b = Shader::from_wesl(
            r#"
import bevy_b::bindings::batch_b;
@fragment
fn fragment() -> @location(0) vec4<f32> { return batch_b[0]; }
"#,
            "shaders/root_b.wesl",
        );

        cache.set_shader(id(1), lib_a);
        cache.set_shader(id(2), lib_b);
        cache.set_shader(id(3), root_a);
        cache.set_shader(id(4), root_b);

        let compiled_a = cache.get(0, id(3), &[]).unwrap();
        let compiled_b = cache.get(1, id(4), &[]).unwrap();
        assert!(compiled_a.contains("= 3;") && !compiled_a.contains("= 7;"));
        assert!(compiled_b.contains("= 7;") && !compiled_b.contains("= 3;"));
    }

    #[test]
    fn cyclic_import_invalidation() {
        let cache = test_cache();
        let id = |n| AssetId::Uuid {
            uuid: bevy_asset::uuid::Uuid::from_u128(n),
        };
        let module_a = Shader::from_wesl(
            "import bevy_cycle::b::from_b;\nfn from_a() -> f32 { return 1.0; }",
            "embedded://bevy_cycle/a.wesl",
        );
        let module_b = Shader::from_wesl(
            "import bevy_cycle::a::from_a;\nfn from_b() -> f32 { return 2.0; }",
            "embedded://bevy_cycle/b.wesl",
        );
        cache.set_shader(id(1), module_a);
        cache.set_shader(id(2), module_b);
        let module_a = Shader::from_wesl(
            "import bevy_cycle::b::from_b;\nfn from_a() -> f32 { return 3.0; }",
            "embedded://bevy_cycle/a.wesl",
        );
        cache.set_shader(id(1), module_a);
    }

    #[test]
    fn defs_that_are_not_mentioned_share_a_module() {
        let cache = test_cache();
        let (_, _, root_id) = set_test_shaders(&cache);

        let bright = cache.get(0, root_id, &["BRIGHT".into()]).unwrap();
        let more_defs = [
            ShaderDefVal::UInt("NUMBER".into(), 1),
            "BRIGHT".into(),
            "OTHER".into(),
        ];
        let also_bright = cache.get(1, root_id, &more_defs).unwrap();
        assert!(Arc::ptr_eq(&bright, &also_bright));

        let dark = cache.get(2, root_id, &["OTHER".into()]).unwrap();
        assert!(!dark.contains("+ 0.1"));
        let switched_off = ShaderDefVal::Bool("BRIGHT".into(), false);
        let also_dark = cache.get(3, root_id, &[switched_off]).unwrap();
        assert!(Arc::ptr_eq(&dark, &also_dark));
    }

    /// No import statement tells that the root shader depends on what the other one mentions.
    #[test]
    fn defs_of_a_shader_that_is_used_by_path() {
        let (maths_id, lighting_id, root_id) = test_ids();
        let shaders = || {
            [
                (
                    maths_id,
                    Shader::from_wesl(
                        r#"
@if(BRIGHT) fn value() -> f32 { return constants::BRIGHTNESS; }
@if(!BRIGHT) fn value() -> f32 { return 0.5; }
@if(BRIGHT) fn only_if_bright() -> f32 { return 4.0; }
"#,
                        "embedded://bevy_render/maths.wesl",
                    ),
                ),
                (
                    lighting_id,
                    Shader::from_wesl(
                        "@fragment fn main() -> @location(0) f32 { return bevy_render::maths::value(); }",
                        "shaders/value.wesl",
                    ),
                ),
                (
                    root_id,
                    Shader::from_wesl(
                        "@fragment fn main() -> @location(0) f32 { return bevy_render::maths::only_if_bright(); }",
                        "shaders/only_if_bright.wesl",
                    ),
                ),
            ]
        };
        let bright = |brightness| {
            [
                "BRIGHT".into(),
                ShaderDefVal::Int("BRIGHTNESS".into(), brightness),
            ]
        };

        for bright_first in [false, true] {
            let cache = test_cache();
            for (id, shader) in shaders() {
                cache.set_shader(id, shader);
            }
            let get_dark = || cache.get(0, lighting_id, &[]).unwrap();
            if !bright_first {
                assert!(get_dark().contains("0.5"));
            }
            for brightness in [2, 3] {
                let compiled = cache.get(1, lighting_id, &bright(brightness)).unwrap();
                assert!(compiled.contains(&format!("= {brightness};")));
                assert!(!compiled.contains("0.5"));
            }
            assert!(get_dark().contains("0.5"));

            let compiled = cache.get(2, root_id, &bright(2)).unwrap();
            assert!(compiled.contains("4.0"));
            assert!(cache.get(3, root_id, &[]).is_err());
        }
    }

    #[test]
    fn threads_that_need_the_same_module_create_it_once() {
        let cache = ShaderCache::new(AtomicUsize::new(0), |modules, source, _| {
            modules.fetch_add(1, Ordering::Relaxed);
            match source {
                ShaderCacheSource::Wgsl(wgsl) => Ok(wgsl),
                _ => panic!("expected wgsl output"),
            }
        });
        let (maths, lighting, root) = test_shaders();
        let (maths_id, lighting_id, root_id) = test_ids();
        cache.set_shader(maths_id, maths);
        cache.set_shader(lighting_id, lighting);
        cache.set_shader(root_id, root);

        std::thread::scope(|scope| {
            for pipeline in 0..16 {
                let cache = &cache;
                scope.spawn(move || {
                    let is_bright = pipeline % 2 == 0;
                    let shader_defs = [ShaderDefVal::Bool("BRIGHT".into(), is_bright)];
                    let compiled = cache.get(pipeline, root_id, &shader_defs).unwrap();
                    assert_eq!(compiled.contains("+ 0.1"), is_bright);
                });
            }
        });
        assert_eq!(cache.device.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn a_shader_is_replaced_while_a_module_is_created() {
        struct PauseFirst {
            is_first: AtomicBool,
            started: Barrier,
            replaced: Barrier,
        }
        let device = PauseFirst {
            is_first: AtomicBool::new(true),
            started: Barrier::new(2),
            replaced: Barrier::new(2),
        };
        let cache = ShaderCache::new(device, |device, source, _| {
            if device.is_first.swap(false, Ordering::Relaxed) {
                device.started.wait();
                device.replaced.wait();
            }
            match source {
                ShaderCacheSource::Wgsl(wgsl) => Ok(wgsl),
                _ => panic!("expected wgsl output"),
            }
        });
        let (maths, lighting, root) = test_shaders();
        let (maths_id, lighting_id, root_id) = test_ids();
        cache.set_shader(maths_id, maths);
        cache.set_shader(lighting_id, lighting);
        cache.set_shader(root_id, root);

        std::thread::scope(|scope| {
            scope.spawn(|| cache.get(5, root_id, &[]).unwrap());
            cache.device.started.wait();
            let new_maths = Shader::from_wesl(
                "fn double(x: f32) -> f32 { return x + x; }",
                "embedded://bevy_render/maths.wesl",
            );
            let pipelines_to_queue = cache.set_shader(maths_id, new_maths);
            cache.device.replaced.wait();
            assert_eq!(pipelines_to_queue, [5]);
        });
        assert!(cache.get(5, root_id, &[]).unwrap().contains("x + x"));
    }

    #[test]
    fn a_mistake_that_the_device_finds_is_shown_in_the_source() {
        let cache = ShaderCache::<String, ()>::new((), |_, _, _| {
            Err(ShaderCacheError::CreateShaderModule("rejected".into()))
        });
        let (maths_id, _, root_id) = test_ids();
        let wrong = "@fragment fn main() -> @location(0) f32 { return undeclared; }";
        cache.set_shader(root_id, Shader::from_wesl(wrong, "shaders/wrong.wesl"));
        let error = cache.get(0, root_id, &[]).unwrap_err();
        assert!(
            matches!(&error, ShaderCacheError::ProcessShaderError(message)
                if message.contains("return undeclared;")),
            "{error}"
        );

        let right = "@fragment fn main() -> @location(0) f32 { return 1.0; }";
        cache.set_shader(maths_id, Shader::from_wesl(right, "shaders/right.wesl"));
        assert!(matches!(
            cache.get(1, maths_id, &[]),
            Err(ShaderCacheError::CreateShaderModule(_))
        ));
    }

    fn set_test_shaders(
        cache: &ShaderCache<String, ()>,
    ) -> (AssetId<Shader>, AssetId<Shader>, AssetId<Shader>) {
        let (maths, lighting, root) = test_shaders();
        let (maths_id, lighting_id, root_id) = test_ids();
        cache.set_shader(maths_id, maths);
        cache.set_shader(lighting_id, lighting);
        cache.set_shader(root_id, root);
        (maths_id, lighting_id, root_id)
    }
}
