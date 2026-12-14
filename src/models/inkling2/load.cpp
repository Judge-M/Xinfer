#include "models/inkling2/load.h"

#include <algorithm>

namespace ninfer::models::inkling2 {
namespace {

bool shares_object(const artifact::ParameterReference& a, const artifact::ParameterReference& b) {
    for (const auto& pa : a.binding.parts)
        for (const auto& pb : b.binding.parts)
            if (pa.object == pb.object) return true;
    return false;
}

void move_weight_to_host(SelectedWeights& selection, WeightId id) {
    for (const auto& part : selection.bindings.at(id.index).parts) {
        selection.requests.at(part.request).device      = Device::cpu();
        selection.requests.at(part.request).host_access = artifact::HostAccess::CudaTransfer;
    }
}

void move_bank_matrix_to_host(std::vector<artifact::TensorRequest>& requests, std::size_t request) {
    requests.at(request).device             = Device::cpu();
    requests.at(request).host_access        = artifact::HostAccess::CudaTransfer;
    requests.at(request).allow_file_mapping = true;
}

ExpertBankSource bind_offloaded_bank(const artifact::MaterializedArtifact& backing,
                                     std::span<const artifact::StorageId> requests,
                                     std::span<const WeightParent> parents,
                                     const ExpertSelection& bank) {
    if (!bank.packed || !bank.packed->logical_ids.empty())
        throw artifact::ArtifactError("Inkling2 HostExperts requires packed complete banks");
    const auto gu_id      = requests[bank.packed->gate_up];
    const auto dn_id      = requests[bank.packed->down];
    const auto& gu_parent = parents[gu_id.index];
    const auto& dn_parent = parents[dn_id.index];
    const auto count      = static_cast<std::uint32_t>(gu_parent.geometry.shape.at(0));
    const auto gu_rows    = static_cast<std::uint32_t>(gu_parent.geometry.shape.at(1));
    const auto dn_rows    = static_cast<std::uint32_t>(dn_parent.geometry.shape.at(1));
    return {
        bind_weight_bank(gu_parent,
                         describe_weight_bank(gu_parent.geometry, {0, count, gu_rows, gu_rows})),
        bind_weight_bank(dn_parent,
                         describe_weight_bank(dn_parent.geometry, {0, count, dn_rows, dn_rows})),
        backing.host_transfer_view(gu_id),
        backing.host_transfer_view(dn_id),
    };
}

} // namespace

ResolvedLoadPlan::ResolvedLoadPlan(const artifact::Reader& reader,
                                   std::shared_ptr<const ModelDefinition> definition, RankPlan rank,
                                   SelectedWeights selection,
                                   artifact::MaterializationPlan materialization, Device device,
                                   std::vector<Device> tensor_devices, bool offload_experts)
    : reader_(&reader), definition_(std::move(definition)), rank_(std::move(rank)),
      selection_(std::move(selection)), materialization_(std::move(materialization)),
      device_(device), tensor_devices_(std::move(tensor_devices)),
      offload_experts_(offload_experts) {
    parents_.reserve(materialization_.tensors.size());
    for (std::size_t i = 0; i < materialization_.tensors.size(); ++i)
        parents_.push_back(
            {materialization_.tensors[i].geometry, tensor_devices_.at(i), nullptr, {}});
    descriptions_ = bind_selected_weights(definition_->weight_data(), selection_,
                                          materialization_.requests, parents_);
}

ResolvedLoadPlan resolve_rank_load(const artifact::Reader& reader,
                                   std::shared_ptr<const ModelDefinition> definition, RankPlan rank,
                                   Device device, std::optional<Device> main_experts,
                                   bool embedding_host) {
    if (!definition || definition->artifact_id() != reader.artifact_id())
        throw artifact::ArtifactError("Inkling2 definition belongs to another artifact");
    const auto expert_device = main_experts.value_or(device);
    if (device.type() != DeviceType::CUDA ||
        (expert_device != device && expert_device != Device::cpu()))
        throw artifact::ArtifactError("Inkling2 rank weights require a CUDA GPU or CPU offload");
    if (rank.experts.size() != definition->expert_banks().size())
        throw artifact::ArtifactError("Inkling2 rank expert ownership differs from its definition");

    const bool offload_experts = expert_device == Device::cpu();
    std::vector<ExpertWeightPartition> experts(definition->expert_banks().size());
    for (const auto& layer : definition->weights().text.layers) {
        const auto& m            = layer.moe;
        experts.at(m.bank.index) = {definition->expert_banks()[m.bank.index],
                                    {m.gate, m.up, m.down},
                                    rank.experts[m.bank.index]};
    }
    auto selection = select_weights(reader, definition->parameters(), definition->weight_data(),
                                    rank.assemblies, experts, device);
    if (embedding_host) {
        const auto& weights = definition->weights();
        const auto& head    = definition->parameter(weights.text.head);
        auto is_linear_shared = [&](WeightId id) {
            const auto& emb = definition->parameter(id);
            if (shares_object(emb, head)) return true;
            if (weights.dspark &&
                (shares_object(emb, definition->parameter(weights.dspark->output_head)) ||
                 shares_object(emb, definition->parameter(weights.dspark->markov.fold_weight))))
                return true;
            return false;
        };
        if (!is_linear_shared(weights.text.embedding))
            move_weight_to_host(selection, weights.text.embedding);
        if (weights.dspark && !is_linear_shared(weights.dspark->embedding))
            move_weight_to_host(selection, weights.dspark->embedding);
    }
    if (offload_experts) {
        for (const auto& bank : selection.experts) {
            if (!bank.packed || !bank.packed->logical_ids.empty())
                throw artifact::ArtifactError(
                    "Inkling2 HostExperts requires complete expert banks on CPU");
            move_bank_matrix_to_host(selection.requests, bank.packed->gate_up);
            move_bank_matrix_to_host(selection.requests, bank.packed->down);
        }
    }

    auto storage = artifact::plan_materialization(reader, selection.requests);
    std::vector<Device> tensor_devices(storage.tensors.size(), device);
    for (std::size_t r = 0; r < selection.requests.size(); ++r)
        tensor_devices.at(storage.requests.at(r).index) = selection.requests[r].device;

    return {reader,
            std::move(definition),
            std::move(rank),
            std::move(selection),
            std::move(storage),
            device,
            std::move(tensor_devices),
            offload_experts};
}

std::unique_ptr<ModelShard> materialize_model(ResolvedLoadPlan&& plan, DeviceContext& device,
                                              const StartupObserver* observer) {
    if (!plan.definition_) throw artifact::ArtifactError("Inkling2 load plan was already consumed");
    if (plan.device_ != device.device())
        throw artifact::ArtifactError("Inkling2 materialization device differs from its plan");
    auto definition         = std::move(plan.definition_);
    const auto parent_count = plan.materialization_.tensors.size();
    auto requests           = std::move(plan.materialization_.requests);
    auto backing            = artifact::materialize(*plan.reader_, std::move(plan.materialization_),
                                                    device.transfer_view(), observer);
    auto out                = std::unique_ptr<ModelShard>(
        new ModelShard(std::move(definition), std::move(plan.rank_), std::move(backing)));
    out->parents_.reserve(parent_count);
    for (std::size_t i = 0; i < parent_count; ++i)
        out->parents_.push_back(out->backing_.parent({i}, plan.tensor_devices_.at(i)));
    out->weights_ = bind_selected_weights(out->definition_->weight_data(), plan.selection_,
                                          requests, out->parents_);
    if (!plan.offload_experts_) {
        out->experts_ =
            bind_selected_experts(plan.selection_, requests, out->parents_, device.device());
    } else {
        out->expert_banks_.reserve(plan.selection_.experts.size());
        for (const auto& bank : plan.selection_.experts)
            out->expert_banks_.push_back(
                bind_offloaded_bank(out->backing_, requests, out->parents_, bank));
    }
    out->expert_descriptions_ = std::move(plan.selection_.expert_descriptions);
    return out;
}

} // namespace ninfer::models::inkling2
