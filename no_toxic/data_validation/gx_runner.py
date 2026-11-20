import copy
import json
import os
from pathlib import Path
import shutil
import great_expectations as gx

RESULT_FORMAT = {
    'result_format': 'BASIC',
    'partial_unexpected_count': 0,
    'include_unexpected_rows': False,
}

SOFT_EXPECTATIONS = {
    'expect_text_property_outliers_to_be_below',
    'expect_property_label_correlation_to_be_below',
}


class StageRunner:
    def __init__(self, stage, docs_dir='reports/gx_docs'):
        self.stage = stage
        self.site_name = f'{stage}_docs'
        self.context = gx.get_context(mode='ephemeral')

        stage_docs_path = (Path(docs_dir) / stage).resolve()
        # Rimuove i Data Docs dei run precedenti per evitare accumulo di file timestampati su Git
        shutil.rmtree(stage_docs_path, ignore_errors=True)
        stage_docs_path.mkdir(parents=True, exist_ok=True)

        self.context.add_data_docs_site(
            site_name=self.site_name,
            site_config={
                'class_name': 'SiteBuilder',
                'store_backend': {
                    'class_name': 'TupleFilesystemStoreBackend',
                    'base_directory': str(stage_docs_path),
                },
                'site_index_builder': {
                    'class_name': 'DefaultSiteIndexBuilder',
                },
            },
        )

        self.source = self.context.data_sources.add_pandas(name=f'{stage}_pandas')
        self.results = []
        self.summary = {'stage': stage, 'splits': {}}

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
                name=f'{name}_validation', data=batch, suite=suite
            )
        )
        checkpoint = self.context.checkpoints.add(
            gx.checkpoint.checkpoint.Checkpoint(
                name=f'{name}_checkpoint',
                validation_definitions=[definition],
                result_format=RESULT_FORMAT,
            )
        )
        result = checkpoint.run(batch_parameters={'dataframe': frame})

        hard_failed = []
        soft_failed = []
        total = 0
        for validation_result in result.run_results.values():
            total += len(validation_result.results)
            for item in validation_result.results:
                if not item.success:
                    cfg = item.expectation_config
                    kind = getattr(cfg, 'type', 'expectation')
                    column = cfg.kwargs.get('column', 'table')
                    observed = item.result.get('observed_value') if item.result else None
                    if kind in SOFT_EXPECTATIONS:
                        soft_failed.append((kind, column, observed))
                    else:
                        hard_failed.append((kind, column, observed))

        stage_passed = len(hard_failed) == 0
        status = 'PASS' if not hard_failed and not soft_failed else ('WARN' if stage_passed else 'FAIL')
        passed_count = total - len(hard_failed) - len(soft_failed)

        print(f'\n{name}: {passed_count}/{total} checks passed — {status}')
        for kind, column, observed in hard_failed:
            print(f'  FAIL [BLOCKING] {kind} [{column}] observed={str(observed)[:100]}')
        for kind, column, observed in soft_failed:
            print(f'  WARN [NON-BLOCKING] {kind} [{column}] observed={str(observed)[:100]}')

        self.summary['splits'][name] = {
            'status': status,
            'passed': passed_count,
            'total': total,
            'blocking_failures': [{'type': k, 'column': c, 'observed': o} for k, c, o in hard_failed],
            'warnings': [{'type': k, 'column': c, 'observed': o} for k, c, o in soft_failed],
        }
        self.results.append(stage_passed)
        return stage_passed

    def finish(self):
        docs = self.context.build_data_docs(site_names=[self.site_name])
        print('\nData Docs:', docs)
        if os.getenv('GX_OPEN_DATA_DOCS', '0') == '1':
            self.context.open_data_docs(site_name=self.site_name)

        success = len(self.results) == 3 and all(self.results)
        self.summary['overall_success'] = success

        report_dir = Path('reports')
        report_dir.mkdir(parents=True, exist_ok=True)
        report_path = report_dir / f'gx_{self.stage}.json'
        report_path.write_text(json.dumps(self.summary, indent=2, default=str))

        print(f'\nOVERALL {self.stage.upper()} VALIDATION:', 'PASS' if success else 'FAIL')
        return 0 if success else 1


def project_root(script_path):
    return Path(script_path).resolve().parents[2]