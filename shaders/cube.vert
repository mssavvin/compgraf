#version 450

layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;

layout(location = 0) out vec3 v_world_pos;
layout(location = 1) out vec3 v_world_normal;
layout(location = 2) out vec2 v_uv;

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

void main() {
    vec4 world = object.model * vec4(in_position, 1.0);
    v_world_pos = world.xyz;
    v_world_normal = mat3(object.normal_matrix) * in_normal;
    v_uv = in_uv;
    gl_Position = scene.view_proj * world;
}