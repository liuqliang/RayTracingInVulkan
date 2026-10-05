#include "Assets/Model.hpp"
#include <stdexcept>

static void require(bool condition) {
    if (!condition) throw std::runtime_error("OBJ attribute regression");
}

int main(int argc, char **argv) {
    require(argc == 3);
    std::vector<Assets::Texture> textures;
    std::vector<Assets::CustomMaterial> materials;
    auto model = std::string(argv[2]) == "plain"
        ? Assets::Model::LoadModel(argv[1])
        : Assets::Model::LoadModel(argv[1], textures, materials);
    require(model.Indices().size() == 6);
    require(model.Vertices().size() == 6);
    for (size_t i = 0; i < 6; ++i) {
        const auto &vertex = model.Vertices().at(model.Indices().at(i));
        require(vertex.Position == glm::vec3(i % 3 == 1, i % 3 == 2, 0));
        const bool missingNormal = i < 3 &&
            std::string(argv[1]).find("mixed_uv.obj") == std::string::npos;
        require(vertex.Normal == (missingNormal ? glm::vec3(0) : glm::vec3(0, 0, 1)));
        require(vertex.TexCoord == (i < 3 ? glm::vec2(0) : glm::vec2(0.25, 0.25)));
        require(vertex.MaterialIndex == 0);
    }
}
