# Module index

This page lists the generated module pages by area. Sphinx AutoAPI generates the pages from the source code.

## Package root

- {mod}`pyTorchAutoForge`

## Runtime and external interfaces

- {mod}`pyTorchAutoForge.api`
- {mod}`pyTorchAutoForge.api.export`
- {mod}`pyTorchAutoForge.api.export.model_export`
- {mod}`pyTorchAutoForge.api.matlab`
- {mod}`pyTorchAutoForge.api.matlab.TorchModelMATLABwrapper`
- {mod}`pyTorchAutoForge.api.mlflow`
- {mod}`pyTorchAutoForge.api.mlflow.mlflow_api`
- {mod}`pyTorchAutoForge.api.onnx`
- {mod}`pyTorchAutoForge.api.onnx.OnnxModelHandler`
- {mod}`pyTorchAutoForge.api.onnx.OnnxRuntimeApi`
- {mod}`pyTorchAutoForge.api.runtime`
- {mod}`pyTorchAutoForge.api.runtime.ModelRuntimeApi`
- {mod}`pyTorchAutoForge.api.tcp`
- {mod}`pyTorchAutoForge.api.tcp.tcpServerPy`
- {mod}`pyTorchAutoForge.api.tcp.tcp_socket_server`
- {mod}`pyTorchAutoForge.api.tcp.tcp_torchModel_eval`
- {mod}`pyTorchAutoForge.api.tensorrt`
- {mod}`pyTorchAutoForge.api.tensorrt.TRTengineExporter`
- {mod}`pyTorchAutoForge.api.tensorrt.TensorrtRuntimeApi`
- {mod}`pyTorchAutoForge.api.torch`
- {mod}`pyTorchAutoForge.api.torch.torchModulesIO`

## Datasets

- {mod}`pyTorchAutoForge.datasets`
- {mod}`pyTorchAutoForge.datasets.AugmentationsBaseClasses`
- {mod}`pyTorchAutoForge.datasets.AugmentationsManager`
- {mod}`pyTorchAutoForge.datasets.DataloaderIndex`
- {mod}`pyTorchAutoForge.datasets.DatasetClasses`
- {mod}`pyTorchAutoForge.datasets.ImagesAugmentation`
- {mod}`pyTorchAutoForge.datasets.LabelsClasses`
- {mod}`pyTorchAutoForge.datasets.auxiliary_functions`
- {mod}`pyTorchAutoForge.datasets.noise_models`
- {mod}`pyTorchAutoForge.datasets.noise_models.FrameCameraErrorModels`
- {mod}`pyTorchAutoForge.datasets.noise_models.GeometricAugs`
- {mod}`pyTorchAutoForge.datasets.noise_models.IntensityAugs`
- {mod}`pyTorchAutoForge.datasets.noise_models.NoiseErrorsAugs`
- {mod}`pyTorchAutoForge.datasets.noise_models.OpticsErrorsAugs`
- {mod}`pyTorchAutoForge.datasets.vector_error_models`
- {mod}`pyTorchAutoForge.datasets.vector_error_models.VectorErrorsBaseClasses`

## Evaluation and explainability

- {mod}`pyTorchAutoForge.evaluation`
- {mod}`pyTorchAutoForge.evaluation.ModelEvaluator`
- {mod}`pyTorchAutoForge.evaluation.ModelProfiler`
- {mod}`pyTorchAutoForge.evaluation.ResultsPlotter`
- {mod}`pyTorchAutoForge.evaluation.metrics`
- {mod}`pyTorchAutoForge.evaluation.explainability`
- {mod}`pyTorchAutoForge.evaluation.explainability.explainer`
- {mod}`pyTorchAutoForge.evaluation.explainability.groups`
- {mod}`pyTorchAutoForge.evaluation.explainability.plots`
- {mod}`pyTorchAutoForge.evaluation.explainability.result`

## Classical machine learning

- {mod}`pyTorchAutoForge.classical_ml`
- {mod}`pyTorchAutoForge.classical_ml.symbolic_regression`
- {mod}`pyTorchAutoForge.classical_ml.xgboost_regression`

## Model building

- {mod}`pyTorchAutoForge.model_building`
- {mod}`pyTorchAutoForge.model_building.ModelAssembler`
- {mod}`pyTorchAutoForge.model_building.ModelAutoBuilder`
- {mod}`pyTorchAutoForge.model_building.factories.block_factories`
- {mod}`pyTorchAutoForge.model_building.backbones`
- {mod}`pyTorchAutoForge.model_building.backbones.base_backbones`
- {mod}`pyTorchAutoForge.model_building.backbones.efficient_net`
- {mod}`pyTorchAutoForge.model_building.backbones.image_processing_operators`
- {mod}`pyTorchAutoForge.model_building.backbones.input_adapters`
- {mod}`pyTorchAutoForge.model_building.backbones.spatial_features_operators`
- {mod}`pyTorchAutoForge.model_building.conditioning`
- {mod}`pyTorchAutoForge.model_building.convolutionalBlocks`
- {mod}`pyTorchAutoForge.model_building.fullyConnectedBlocks`
- {mod}`pyTorchAutoForge.model_building.modelBuildingBlocks`
- {mod}`pyTorchAutoForge.model_building.poolingBlocks`
- {mod}`pyTorchAutoForge.model_building.sampling2d`

`ActivationType` and `NormalizationLayerType` have no module page. [Model building](../model_building.md) lists their members.

## Optimization and experiments

- {mod}`pyTorchAutoForge.optimization`
- {mod}`pyTorchAutoForge.optimization.ModelTrainingManager`
- {mod}`pyTorchAutoForge.optimization.lossFunctionsClasses`
- {mod}`pyTorchAutoForge.optimization.training`
- {mod}`pyTorchAutoForge.optimization.training.checkpoint_records`
- {mod}`pyTorchAutoForge.optimization.training.engine`
- {mod}`pyTorchAutoForge.optimization.training.epoch_info`
- {mod}`pyTorchAutoForge.optimization.training.loaders`
- {mod}`pyTorchAutoForge.optimization.training.loss_terms`
- {mod}`pyTorchAutoForge.optimization.training.mode_setters`
- {mod}`pyTorchAutoForge.optimization.training.model_metadata`
- {mod}`pyTorchAutoForge.optimization.training.recovery_checkpoints`
- {mod}`pyTorchAutoForge.optimization.training.run_observers`
- {mod}`pyTorchAutoForge.optimization.training.sample_requests`
- {mod}`pyTorchAutoForge.optimization.training.step_protocols`
- {mod}`pyTorchAutoForge.optimization.training.training_checks`
- {mod}`pyTorchAutoForge.optimization.training.training_plan`
- {mod}`pyTorchAutoForge.optimization.training.training_step`
- {mod}`pyTorchAutoForge.optimization.training.update_policies`
- {mod}`pyTorchAutoForge.optimization.training_console`
- {mod}`pyTorchAutoForge.hparams_optim`
- {mod}`pyTorchAutoForge.hparams_optim.OptunaStudyAnalyzer`
- {mod}`pyTorchAutoForge.hparams_optim.seedNewOptunaStudy`
- {mod}`pyTorchAutoForge.monitoring`
- {mod}`pyTorchAutoForge.monitoring.run_logger_protocol`
- {mod}`pyTorchAutoForge.monitoring.run_loggers`

## Command line

- {mod}`pyTorchAutoForge.cli`
- {mod}`pyTorchAutoForge.cli.main`

## Setup and utilities

- {mod}`pyTorchAutoForge.setup`
- {mod}`pyTorchAutoForge.setup.AutoForgeInit`
- {mod}`pyTorchAutoForge.setup.BaseConfigClass`
- {mod}`pyTorchAutoForge.utils`
- {mod}`pyTorchAutoForge.utils.DeviceManager`
- {mod}`pyTorchAutoForge.utils.LossLandscapeVisualizer`
- {mod}`pyTorchAutoForge.utils.argument_parsers`
- {mod}`pyTorchAutoForge.utils.context_management`
- {mod}`pyTorchAutoForge.utils.conversion_utils`
- {mod}`pyTorchAutoForge.utils.rename_images`
- {mod}`pyTorchAutoForge.utils.timing_utils`
- {mod}`pyTorchAutoForge.utils.utils`
