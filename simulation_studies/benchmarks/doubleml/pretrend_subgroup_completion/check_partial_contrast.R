options(doubleml.pretrend.source_only=TRUE)
base <- 'DiD-BCF/simulation_studies/benchmarks/doubleml/pretrend_subgroup_completion'
raw_dir <- if (dir.exists(file.path(base,'raw'))) file.path(base,'raw') else 'DiD-BCF/.local_experiment_archive/intermediate/20261110_runtime/doubleml_pretrend_20261110/raw'
source(file.path(base,'source/DoubleML_pretrend.R'))
loadfit <- function(arm) {
 d<-read.csv(file.path(raw_dir,paste0('PT_violation_g40_d1_r093_',arm,'.csv')))
 list(kk=d$k,att=d$estimate,se=d$se,V=as.matrix(d[,paste0('v',d$k+5),drop=FALSE]))
}
hi<-loadfit('X2hi');lo<-loadfit('X2lo')
rows <- contrast_rows(hi,lo,'X2',0)
write.csv(finalize(rows,93,200,'canonical','PT_violation_g40',1,'doubleml'),file.path(base,'partial_contrast_R_reference.csv'),row.names=FALSE)
stopifnot(length(hi$kk)==2,length(lo$kk)==3,length(rows)==5)
