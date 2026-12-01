# Output format

```{include} ../src/elynx/output_format.txt
```

Directory layout (mirrors the ELAsTiCC2 training sample):

```
<output_root>/<GENVERSION>/
    A_FORMAT.TXT  A_MODEL_SUMMARY.TXT  classid_gentype_map.csv
    <GENVERSION>_<MODEL>/
        <GENVERSION>_<MODEL>-0001_HEAD.FITS.gz
        <GENVERSION>_<MODEL>-0001_PHOT.FITS.gz
        <GENVERSION>_<MODEL>-0001_TRUEGRID.FITS.gz
        ...
        <GENVERSION>_<MODEL>.DUMP  .LIST  .README
        parquet/<GENVERSION>_<MODEL>-0001_{HEAD,PHOT,TRUEGRID}.parquet
```

Differences from ELAsTiCC: PHOT contains several surveys (column `SURVEY`, with `BAND` the
filter name within that survey) and the extra truth columns; the TRUEGRID files are new; no AVRO
alert stream is produced.
