API reference
=============

.. automodule:: elynx.pipeline
   :members:

.. automodule:: elynx.simulate
   :members:

.. automodule:: elynx.zmax
   :members:

.. automodule:: elynx.rates
   :members:

.. automodule:: elynx.models.factory
   :members:

.. automodule:: elynx.models.templates
   :members:

.. automodule:: elynx.surveys.base
   :members:

.. automodule:: elynx.surveys.ps1
   :members:

.. automodule:: elynx.surveys.custom
   :members:

.. automodule:: elynx.madeup
   :members:

.. automodule:: elynx.surveys.roman
   :members:

.. automodule:: elynx.surveys.rubin
   :members:

.. automodule:: elynx.surveys.ztf
   :members:

.. automodule:: elynx.surveys.decam
   :members:

.. automodule:: elynx.surveys.euclid
   :members:

.. automodule:: elynx.surveys.jwst
   :members:

.. automodule:: elynx.hosts
   :members:

.. automodule:: elynx.hostsed
   :members:

.. automodule:: elynx.io
   :members:

.. automodule:: elynx.config
   :members:

.. automodule:: elynx.cards
   :members:

.. automodule:: elynx.host_images
   :members:

.. automodule:: elynx.real_host_images
   :members:

.. automodule:: elynx.plotting
   :members:

.. automodule:: elynx.sharing
   :members:

.. automodule:: elynx.hats_export
   :members:

.. automodule:: elynx.zenodo
   :members:

.. automodule:: elynx.recipe
   :members: record_step, finish_step, record_done, copy_recipe, read_recipe, show, reconstruct,
             code_state, package_versions, configs_archive, data_manifest

.. automodule:: elynx.rebuild
   :members: rebuild, check_steps, plan, replay

Training data (``elynx_data``)
------------------------------

.. automodule:: elynx_data.catalog
   :members:

.. automodule:: elynx_data.classmap
   :members:

.. automodule:: elynx_data.splits
   :members:

.. automodule:: elynx_data.prepare
   :members:

.. automodule:: elynx_data.export
   :members: export, band_table

.. automodule:: elynx_data.reader
   :members:

.. automodule:: elynx_data.surveycard
   :members:

.. automodule:: elynx_data.host_images
   :members:

.. automodule:: elynx_data.torch_data
   :members: make_loader, leave_out, multi_view_loader, to_device, LightCurveDataset, BatchSampler, Loader

.. automodule:: elynx_data.balance
   :members:

.. automodule:: elynx_data.targets
   :members:

.. automodule:: elynx_data.transforms
   :members:

.. automodule:: elynx_data.views
   :members:

.. automodule:: elynx_data.recipes
   :members:

.. automodule:: elynx_data.seldon
   :members:

.. automodule:: elynx_data.alerts
   :members: alert_schema, write_alerts

.. automodule:: elynx_data.encodings
   :members:

.. automodule:: elynx_data.store
   :members: PointStore, open_shard

.. automodule:: elynx_data.checks
   :members: shortcut_check

.. automodule:: elynx_data.bench
   :members:

Benchmarks (``elynx_data.benchmarks``)
--------------------------------------

.. automodule:: elynx_data.benchmarks.elasticc
   :members: convert, convert_chunk, class_names

.. automodule:: elynx_data.benchmarks.classes
   :members:

.. automodule:: elynx_data.benchmarks.features
   :members: features, object_features

.. automodule:: elynx_data.benchmarks.config
   :members: load_config, default_config_text

.. automodule:: elynx_data.benchmarks.run_features
   :members: subsample, side_features, run_features

.. automodule:: elynx_data.benchmarks.report
   :members:

.. automodule:: elynx_data.benchmarks.compare
   :members: derive, compare_samples, comparison_table, run_compare

.. automodule:: elynx_data.benchmarks.classify
   :members: labels, split, make_model, scores, class_rates, run_classify

.. automodule:: elynx_data.benchmarks.domain
   :members: domain_auc, run_domain

.. automodule:: elynx_data.benchmarks.regress
   :members: elynx_peakmag, targets, common_range, metrics, make_regressor, run_regress

.. automodule:: elynx_data.benchmarks.sequence
   :members: make_exports, build_network, train_and_predict, run_sequence

.. automodule:: elynx_data.benchmarks.interpolate
   :members: load_objects, hide, hidden_sets, predict_linear, fit_gp, predict_gp, build_np, train_np,
             predict_np, score, run_interpolate

.. automodule:: elynx_data.benchmarks.forecast
   :members: cut_masks, forecast_sets, predict_simple, run_gp_forecast, build_forecaster,
             train_forecaster, predict_classes, predict_forecast, score_forecasts, run_forecast

.. automodule:: elynx_data.benchmarks.survey_transfer
   :members: wavelength_grid, on_grid, survey_pivots, survey_features, run_surveys
