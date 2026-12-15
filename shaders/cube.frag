#version 450

layout(location = 0) in vec3 v_world_pos;
layout(location = 1) in vec3 v_world_normal;
layout(location = 2) in vec2 v_uv;

layout(location = 0) out vec4 final_color;

layout(set = 0, binding = 0) uniform SceneUniforms {
    mat4 view_proj;
    mat4 shadow_view_proj;
    vec4 camera_pos;
    vec4 ambient;
    vec4 dir_direction;
    vec4 dir_color;
    ivec4 counts;
} scene;

layout(set = 1, binding = 0) uniform ModelUniforms {
    mat4 model;
    mat4 normal_matrix;
    vec4 albedo;
    vec4 specular;
} object;

layout(set = 1, binding = 1) uniform sampler2D albedo_texture;
layout(set = 0, binding = 3) uniform sampler2DShadow shadow_map;

struct PointLight {
    vec4 position; 
    vec4 color;      
};

struct SpotLight {
    vec4 position;  
    vec4 direction; 
    vec4 color;     
};

layout(std430, set = 0, binding = 1) readonly buffer PointLights {
    PointLight point_lights[];
};

layout(std430, set = 0, binding = 2) readonly buffer SpotLights {
    SpotLight spot_lights[];
};

vec3 blinnPhong(vec3 N, vec3 V, vec3 L, vec3 radiance, vec3 albedo) {
    float ndl = max(dot(N, L), 0.0);
    vec3 H = normalize(L + V);
    float spec = ndl > 0.0 ? pow(max(dot(N, H), 0.0), object.specular.w) : 0.0;
    return radiance * (albedo * ndl + object.specular.rgb * spec);
}

float shadowFactor(vec3 world_pos) {
    vec4 p = scene.shadow_view_proj * vec4(world_pos, 1.0);
    vec3 ndc = p.xyz / p.w;
    vec2 uv = ndc.xy * 0.5 + 0.5;
    int radius = scene.counts.w;

    // Match each depth comparison to the local slope of the receiving surface.
    vec3 dx = dFdx(vec3(uv, ndc.z));
    vec3 dy = dFdy(vec3(uv, ndc.z));
    vec3 plane = cross(dx, dy);
    if (ndc.z < 0.0 || ndc.z > 1.0 || any(lessThan(uv, vec2(0))) ||
        any(greaterThan(uv, vec2(1)))) return 1.0;
    if (radius == 0) return textureLod(shadow_map, vec3(uv, ndc.z), 0.0);

    vec2 slope = abs(plane.z) > 1e-10 ? -plane.xy / plane.z : vec2(0);
    vec2 texel = 1.0 / vec2(textureSize(shadow_map, 0));
    // Fixed-cost disk PCF. Rotate each sample by the golden angle.
    const int taps = 32;
    const mat2 turn = mat2(-0.737369, 0.675490, -0.675490, -0.737369);
    vec2 direction = vec2(1, 0);
    float visibility = 0.0;
    for (int i = 0; i < taps; ++i) {
        float distanceFromCenter = sqrt((float(i) + 0.5) / float(taps));
        vec2 offset = texel * float(radius) * distanceFromCenter * direction;
        float depth = ndc.z + dot(slope, offset);
        visibility += textureLod(shadow_map, vec3(uv + offset, depth), 0.0);
        direction = turn * direction;
    }
    return visibility / float(taps);
}

void main() {
    vec4 texel = texture(albedo_texture, v_uv);
    if (texel.a < 0.01) discard;
    vec3 albedo = texel.rgb * object.albedo.rgb;

    vec3 N = normalize(v_world_normal);
    vec3 V = normalize(scene.camera_pos.xyz - v_world_pos);

    vec3 color = scene.ambient.rgb * albedo;

    vec3 Ld = -normalize(scene.dir_direction.xyz);
    float shadow = (scene.counts.z != 0) ? shadowFactor(v_world_pos) : 1.0;
    color += blinnPhong(N, V, Ld, scene.dir_color.rgb, albedo) * shadow;


    for (int i = 0; i < scene.counts.x; ++i) {
        vec3 to_light = point_lights[i].position.xyz - v_world_pos;
        float dist2 = max(dot(to_light, to_light), 1e-4);
        vec3 L = to_light * inversesqrt(dist2);
        color += blinnPhong(N, V, L, point_lights[i].color.rgb / dist2, albedo);
    }

    for (int i = 0; i < scene.counts.y; ++i) {
        SpotLight s = spot_lights[i];
        vec3 to_light = s.position.xyz - v_world_pos;
        float dist2 = max(dot(to_light, to_light), 1e-4);
        vec3 L = to_light * inversesqrt(dist2);

        float cos_theta = dot(-L, normalize(s.direction.xyz));
        float cos_inner = s.direction.w;
        float cos_outer = s.color.w;
        float edge = clamp((cos_theta - cos_outer) / max(cos_inner - cos_outer, 1e-4), 0.0, 1.0);
        edge = smoothstep(0.0, 1.0, edge);

        color += blinnPhong(N, V, L, s.color.rgb / dist2 * edge, albedo);
    }

    final_color = vec4(color, texel.a);
}