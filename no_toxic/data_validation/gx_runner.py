import os
from pathlib import Path
import great_expectations as gx
import copy

RESULT_FORMAT = {'result_format': 'BASIC', 'partial_unexpected_count': 0,
                 'include_unexpected_rows': False}

class StageRunner:
    def __init__(self, stage):
        self.stage = stage
        self.context = gx.get_context(mode='ephemeral')
        self.source = self.context.data_sources.add_pandas(name=f'{stage}_pandas')
        self.results = []

    def run(self, name, frame, expectations):
       
        asset = self.source.add_dataframe_asset(name=name)
        batch = asset.add_batch_definition_whole_dataframe('whole_dataframe')
        suite = self.context.suites.add(gx.core.expectation_suite.ExpectationSuite(name=name))
        for expectation in expectations:
            fresh_expectation = copy.deepcopy(expectation)
            fresh_expectation.id = None
            suite.add_expectation(fresh_expectation)
        definition = self.context.validation_definitions.add(
            gx.core.validation_definition.ValidationDefinition(
                name=f'{name}_validation', data=batch, suite=suite))
        checkpoint = self.context.checkpoints.add(gx.checkpoint.checkpoint.Checkpoint(
            name=f'{name}_checkpoint', validation_definitions=[definition],
            result_format=RESULT_FORMAT))
        result = checkpoint.run(batch_parameters={'dataframe': frame})
        failed = []
        total = 0
        for validation_result in result.run_results.values():
            total += len(validation_result.results)
            for item in validation_result.results:
                if not item.success:
                    cfg = item.expectation_config
                    kind = getattr(cfg, 'type', 'expectation')
                    column = cfg.kwargs.get('column', 'table')
                    observed = item.result.get('observed_value') if item.result else None
                    failed.append((kind, column, observed))
        print(f'\n{name}: {total-len(failed)}/{total} required checks passed — '
              f'{"PASS" if result.success else "FAIL"}')
        for kind, column, observed in failed:
            # Never print source comment values.
            print(f'  FAIL {kind} [{column}] observed={str(observed)[:100]}')
        self.results.append(bool(result.success))
        return bool(result.success)

    def finish(self):
        print('\nData Docs:', self.context.build_data_docs())
        if os.getenv('GX_OPEN_DATA_DOCS', '1') == '1':
            self.context.open_data_docs()
        success = len(self.results) == 3 and all(self.results)
        print(f'\nOVERALL {self.stage.upper()} VALIDATION:', 'PASS' if success else 'FAIL')
        return 0 if success else 1


def project_root(script_path):
    return Path(script_path).resolve().parents[2]
