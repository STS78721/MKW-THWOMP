// AMD FSR 4.1.2 provider model discovery & safe INT8 Lite stand-in selection for Windows FidelityFX SDK 2.4.0.
// Strictly SHA-256 pinned to AMD's signed amd_fidelityfx_upscaler_vk.dll (4.1.2.4555) so unknown binaries stay Auto.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace st_fsr4 {

enum Model : int {
    MODEL_FP8 = 0,
    MODEL_INT8,
    MODEL_INT8_NAVI2,
    MODEL_LITE,
    MODEL_UNKNOWN,
    MODEL_COUNT
};

enum Selection : int { SELECT_AUTO = 0, SELECT_LITE = 1 };

const char *model_name(Model model);

struct Provider {
    Model model = MODEL_UNKNOWN;
    void **vtable = nullptr;
    bool (*is_supported)(void *, void *) = nullptr;
    const char *class_name = nullptr;
};

struct ScanResult {
    std::vector<Provider> providers;
    bool shape_ok = false;
    bool lite_present = false;
    const char *reason = "";
};

struct KnownLibrary {
    const char *sha256;
    const char *what;
};

struct KnownModule {
    std::string name;
    uintptr_t base = 0;
    size_t size = 0;
    ScanResult result;
    const KnownLibrary *library = nullptr;
    std::string note;
};

KnownModule load_known(const std::string &dir);
bool known_module_is_loaders(const KnownModule &known);
bool install(uintptr_t module_base, const ScanResult &result, const KnownLibrary *library);
void release();
bool hook_installed();
bool has_model(Model model);
void set_model(Selection model);
Selection selected_model();
Model native_model();

}  // namespace st_fsr4
