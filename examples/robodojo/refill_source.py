import copy

from slime.data.data_source import RolloutDataSourceWithBuffer


class SameLayoutSource(RolloutDataSourceWithBuffer):
    def get_samples(self, num_samples):
        pending = getattr(self.args, "_rd_refill_layouts", [])
        if not pending:
            return super().get_samples(num_samples)
        result = []
        for layout in pending[:num_samples]:
            template = next((sample for sample in self.dataset.samples if sample.metadata["rd_layout_sha256"] == layout), None)
            if template is None or template.tokens or template.reward is not None:
                raise ValueError("Missing clean training prompt for rejected layout")
            members = []
            for _ in range(self.args.n_samples_per_prompt):
                sample = copy.deepcopy(template)
                sample.group_index = self.sample_group_index
                sample.index = self.sample_index
                self.sample_index += 1
                members.append(sample)
            self.sample_group_index += 1
            result.append(members)
        del pending[: len(result)]
        return result
