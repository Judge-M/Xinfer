#pragma once

#include <cstddef>
#include <cstdint>

namespace ninfer::runtime {

enum class MeasurementAction : std::uint8_t {
    Reset,
    Begin,
    End,
    Cancel,
    ResetStartup,
    AdjustVramBudget
};

struct MeasurementCommand {
    MeasurementAction action;
    bool profile                 = false;
    std::size_t vram_budget_bytes = 0;
};

// Used on the rank's CUDA thread, after earlier execution and its continuations retire.
class RankMeasurement {
public:
    RankMeasurement() = default;
    ~RankMeasurement();

    RankMeasurement(const RankMeasurement&)            = delete;
    RankMeasurement& operator=(const RankMeasurement&) = delete;

    template <class Program>
    void apply(MeasurementCommand command, Program& program) {
        validate(command);
        switch (command.action) {
        case MeasurementAction::Reset:
        case MeasurementAction::ResetStartup:
            program.reset_measurement_peaks();
            break;
        case MeasurementAction::Begin:
            program.reset_measurement_peaks();
            begin(command.profile);
            break;
        case MeasurementAction::End:
            end();
            break;
        case MeasurementAction::Cancel:
            end();
            break;
        case MeasurementAction::AdjustVramBudget:
            if constexpr (requires { program.adjust_vram_budget(command.vram_budget_bytes); }) {
                (void)program.adjust_vram_budget(command.vram_budget_bytes);
            }
            break;
        }
    }

    void cancel() noexcept;

private:
    void validate(MeasurementCommand command) const;
    void begin(bool profile);
    void end();

    bool active_    = false;
    bool profiling_ = false;
};

} // namespace ninfer::runtime
