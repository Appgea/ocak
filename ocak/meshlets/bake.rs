//! Bake one indexed glTF triangle primitive in mesh-local coordinates.
use anyhow::{ensure, Result};
use bevy::{
    asset::{
        saver::{AssetSaver, SavedAsset},
        RenderAssetUsages,
    },
    mesh::{Indices, PrimitiveTopology},
    pbr::experimental::meshlet::{
        MeshletMesh, MeshletMeshSaver, MESHLET_DEFAULT_VERTEX_POSITION_QUANTIZATION_FACTOR,
    },
    prelude::*,
};
use futures_lite::future::block_on;
use std::{env, fs, path::PathBuf};

fn main() -> Result<()> {
    let args: Vec<PathBuf> = env::args_os().skip(1).map(Into::into).collect();
    let [source, output] = args.as_slice() else {
        anyhow::bail!("usage: bake_meshlet INPUT.gltf OUTPUT.meshlet_mesh");
    };
    let (doc, buffers, _) = gltf::import(source)?;
    let mut primitives = doc.meshes().flat_map(|mesh| mesh.primitives());
    let p = primitives
        .next()
        .ok_or_else(|| anyhow::anyhow!("missing primitive"))?;
    ensure!(primitives.next().is_none(), "expected one primitive");
    ensure!(
        p.mode() == gltf::mesh::Mode::Triangles,
        "expected triangles"
    );
    let r = p.reader(|b| Some(&buffers[b.index()].0));
    let positions: Vec<_> = r
        .read_positions()
        .ok_or_else(|| anyhow::anyhow!("missing positions"))?
        .collect();
    let indices: Vec<_> = r
        .read_indices()
        .ok_or_else(|| anyhow::anyhow!("missing indices"))?
        .into_u32()
        .collect();
    let normals: Vec<_> = r
        .read_normals()
        .ok_or_else(|| anyhow::anyhow!("missing normals"))?
        .collect();
    let uvs: Vec<_> = r
        .read_tex_coords(0)
        .ok_or_else(|| anyhow::anyhow!("missing UVs"))?
        .into_f32()
        .collect();
    ensure!(
        !indices.is_empty() && indices.len() % 3 == 0,
        "invalid triangle count"
    );
    ensure!(
        indices.iter().all(|&i| (i as usize) < positions.len()),
        "index out of range"
    );
    ensure!(
        positions.len() == normals.len() && normals.len() == uvs.len(),
        "attribute count mismatch"
    );
    let mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::MAIN_WORLD,
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
    .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uvs)
    .with_inserted_indices(Indices::U32(indices));
    bevy::tasks::AsyncComputeTaskPool::get_or_init(|| {
        bevy::tasks::TaskPoolBuilder::new().num_threads(8).build()
    });
    let baked = MeshletMesh::from_mesh(&mesh, MESHLET_DEFAULT_VERTEX_POSITION_QUANTIZATION_FACTOR)?;
    let mut bytes = Vec::new();
    block_on(MeshletMeshSaver.save(
        &mut bytes,
        SavedAsset::from_asset(&baked),
        &(),
        "scan.meshlet_mesh".into(),
    ))?;
    let temp = output.with_extension("meshlet_mesh.part");
    fs::write(&temp, bytes)?;
    fs::rename(temp, output)?;
    Ok(())
}
