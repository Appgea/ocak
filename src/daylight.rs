//! Raster shadow settings for outdoor scenes measured in metres.
//!
//! Spawn the bundle from [`sun`] with a transform pointing toward the scene.
//! Add [`camera_shadows`] to each 3D camera that should receive contact shadows.

use crate::{
    light::{CascadeShadowConfig, CascadeShadowConfigBuilder, DirectionalLight},
    pbr::ContactShadows,
};

/// A low daylight sun with contact-hardening shadows and four blended cascades.
pub fn sun() -> (DirectionalLight, CascadeShadowConfig) {
    (
        DirectionalLight {
            illuminance: 20000.0,
            shadow_maps_enabled: true,
            soft_shadow_size: Some(10.0),
            contact_shadows_enabled: true,
            ..Default::default()
        },
        CascadeShadowConfigBuilder {
            first_cascade_far_bound: 16.0,
            maximum_distance: 2100.0,
            ..Default::default()
        }
        .build(),
    )
}

/// Short rays fill gaps where small objects meet the ground.
pub fn camera_shadows() -> ContactShadows {
    ContactShadows {
        linear_steps: 12,
        thickness: 0.05,
        length: 0.2,
    }
}
