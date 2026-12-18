# Ocak

Appgea's game engine. A fork of [Bevy](https://github.com/bevyengine/bevy) 0.20.1, kept close to upstream, trimmed and tuned for our games.

Why: owner, 2026-12-18. Engines built for people to click through are not what agents need. We take the best open engine,
cut what we do not use, and optimize what we do, measured on our own scenes.

## Use

```toml
ocak = { package = "bevy", git = "https://github.com/Appgea/ocak", rev = "<commit>", default-features = false, features = ["ocak"] }
```

Code then reads `use ocak::prelude::*;`. The `ocak` feature is native 3D with raytraced light (Solari), glTF, text and HUD.
A product adds any other Bevy feature it needs by name.

## Rules

- Crates keep their `bevy_*` names, so Bevy releases merge. The product name is Ocak.
- Trim through features, never by deleting upstream crates.
- An optimization lands with a before and after from a product's bench, as `Speed before:` in the commit.
- Upgrade: `git fetch upstream --tags`, merge the release tag, keep `wgpu` equal to the Sèvres client's.
- GitHub Actions stay off. Bevy's workflows are removed.

## Who uses it

- Constantinople's Mese slice: `sevres/tools/engine/city/bevy`, run with `--bench` and `--shoot DIR`.
- Sèvres client: planned, see `sevres/docs/engine/PLAN.md`.

## License

MIT or Apache-2.0, at your option, as Bevy: `LICENSE-MIT` and `LICENSE-APACHE`.
Bevy is the work of its contributors. Their copyright notices stay in place.
