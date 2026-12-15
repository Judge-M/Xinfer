#include "models/glm5next/load.h"

namespace ninfer::models::glm5next {

ResolvedLoadPlan::ResolvedLoadPlan(const artifact::Reader& reader,
                                   std::shared_ptr<const ModelDefinition> definition, RankPlan rank,
                                   SelectedWeights selection,
                                   artifact::MaterializationPlan materialization, Device device,
                                   std::vector<Device> bank_devices, bool whole_bank_requests)
    : reader_(&reader), definition_(std::move(definition)), rank_(std::move(rank)),
      selection_(std::move(selection)), materialization_(std::move(materialization)),
      device_(device), bank_devices_(std::move(bank_devices)),
      whole_bank_requests_(whole_bank_requests) {
    parents_.reserve(materialization_.tensors.size());
    parent_devices_.assign(materialization_.tensors.size(), device);
    for (std::size_t r = 0; r < selection_.requests.size(); ++r)
        parent_devices_.at(materialization_.requests.at(r).index) = selection_.requests[r].device;
    for (std::size_t i = 0; i < materialization_.tensors.size(); ++i)
        parents_.push_back({materialization_.tensors[i].geometry, parent_devices_[i], nullptr, {}});
    descriptions_ = bind_selected_weights(definition_->weight_data(), selection_,
                                          materialization_.requests, parents_);
}

ResolvedLoadPlan resolve_rank_load(const artifact::Reader& reader,
                                   std::shared_ptr<const ModelDefinition> definition, RankPlan rank,
                                   Device device, std::optional<Device> main_experts,
                                   bool embedding_host) {
    if (!definition || definition->artifact_id() != reader.artifact_id())
        throw artifact::ArtifactError("GLM5Next definition belongs to another artifact");
    if (device.type() != DeviceType::CUDA)
        throw artifact::ArtifactError("GLM5Next rank weights require a CUDA device");
    if (rank.experts.size() != definition->expert_banks().size())
        throw artifact::ArtifactError("GLM5Next rank expert ownership differs from its definition");
    if (main_experts && main_experts->type() == DeviceType::CPU && rank.size != 1)
        throw artifact::ArtifactError("GLM5Next Host expert offload requires a single rank");
    std::vector<ExpertWeightPartition> experts(definition->expert_banks().size());
    std::vector<Device> bank_devices(definition->expert_banks().size(), device);
    const bool host_main = main_experts && *main_experts == Device::cpu();
    const auto append    = [&](const MoeWeights& w, bool host) {
        experts.at(w.bank.index) = {definition->expert_banks()[w.bank.index],
                                       {w.gate, w.up, w.down},
                                       rank.experts[w.bank.index]};
        if (host) bank_devices.at(w.bank.index) = Device::cpu();
    };
    for (const auto& layer : definition->weights().text.layers)
        if (const auto* m = std::get_if<MoeWeights>(&layer.ffn)) append(*m, host_main);
    if (definition->weights().mtp) append(definition->weights().mtp->moe, false);
    auto selection = select_weights(reader, definition->parameters(), definition->weight_data(),
                                    rank.assemblies, experts, device);
    if (embedding_host) {
        const auto move_embed = [&](WeightId id) {
            for (const auto& part : selection.bindings.at(id.index).parts) {
                auto& req              = selection.requests.at(part.request);
                req.device             = Device::cpu();
                req.host_access        = artifact::HostAccess::CudaTransfer;
                req.allow_file_mapping = false;
            }
        };
        move_embed(definition->weights().text.embedding);
        if (definition->weights().mtp) move_embed(definition->weights().mtp->embedding);
        if (definition->weights().draft) move_embed(definition->weights().draft->token_embedding);
    }
    if (host_main) {
        for (std::size_t b = 0; b < definition->expert_banks().size(); ++b) {
            if (bank_devices[b] != Device::cpu()) continue;
            const auto& desc = definition->expert_banks()[b];
            auto& packed     = selection.experts.at(b).packed;
            if (!packed)
                throw artifact::ArtifactError("GLM5Next Host expert offload requires packed banks");
            selection.requests[packed->gate_up] = {artifact::whole_tensor(reader, desc.gate_up.object),
                                                   Device::cpu(), artifact::HostAccess::CudaTransfer,
                                                   b + 1, true};
            selection.requests[packed->down]    = {artifact::whole_tensor(reader, desc.down.object),
                                                   Device::cpu(), artifact::HostAccess::CudaTransfer,
                                                   b + 1, true};
        }
    }
    auto storage = artifact::plan_materialization(reader, selection.requests);
    return {reader,
            std::move(definition),
            std::move(rank),
            std::move(selection),
            std::move(storage),
            device,
            std::move(bank_devices),
            host_main};
}

std::unique_ptr<ModelShard> materialize_model(ResolvedLoadPlan&& plan, DeviceContext& device,
                                              const StartupObserver* observer) {
    if (!plan.definition_) throw artifact::ArtifactError("GLM5Next load plan was already consumed");
    if (plan.device_ != device.device())
        throw artifact::ArtifactError("GLM5Next materialization device differs from its plan");
    auto definition         = std::move(plan.definition_);
    const auto parent_count = plan.materialization_.tensors.size();
    auto requests           = std::move(plan.materialization_.requests);
    auto backing            = artifact::materialize(*plan.reader_, std::move(plan.materialization_),
                                                    device.transfer_view(), observer);
    auto out                = std::unique_ptr<ModelShard>(
        new ModelShard(std::move(definition), std::move(plan.rank_), std::move(backing)));
    out->parents_.reserve(parent_count);
    for (std::size_t i = 0; i < parent_count; ++i)
        out->parents_.push_back(out->backing_.parent({i}, plan.parent_devices_.at(i)));
    out->weights_ = bind_selected_weights(out->definition_->weight_data(), plan.selection_,
                                          requests, out->parents_);
    const auto bank_count = out->definition_->expert_banks().size();
    out->experts_.resize(bank_count);
    out->banks_.resize(bank_count);
    for (std::size_t i = 0; i < bank_count; ++i) {
        const auto& bank = plan.selection_.experts[i];
        const auto dev   = plan.bank_devices_.at(i);
        if (dev == Device::cpu()) {
            if (!bank.packed)
                throw artifact::ArtifactError("GLM5Next Host expert offload requires packed banks");
            const auto& desc  = out->definition_->expert_banks()[i];
            const auto& gu_id = requests[bank.packed->gate_up];
            const auto& dn_id = requests[bank.packed->down];
            out->banks_[i]    = {
                WeightBankView{&out->parents_.at(gu_id.index), desc.gate_up.layout},
                WeightBankView{&out->parents_.at(dn_id.index), desc.down.layout},
                out->backing_.host_transfer_view(gu_id),
                out->backing_.host_transfer_view(dn_id)};
        } else {
            const auto parent = [&](std::size_t request) -> const WeightParent& {
                return out->parents_[requests[request].index];
            };
            if (bank.packed) {
                if (bank.packed->logical_ids.empty())
                    out->experts_[i].emplace(parent(bank.packed->gate_up),
                                             parent(bank.packed->down));
                else
                    out->experts_[i].emplace(parent(bank.packed->gate_up),
                                             parent(bank.packed->down), bank.packed->logical_ids,
                                             plan.selection_.expert_descriptions[i].count,
                                             device.device());
            } else {
                std::vector<moe::ResidentExpertEntry> entries;
                for (const auto& e : bank.entries)
                    entries.push_back({e.expert, &parent(e.gate_up), &parent(e.down)});
                out->experts_[i].emplace(entries, plan.selection_.expert_descriptions[i].count,
                                         device.device());
            }
        }
    }
    out->expert_descriptions_ = std::move(plan.selection_.expert_descriptions);
    return out;
}

} // namespace ninfer::models::glm5next
