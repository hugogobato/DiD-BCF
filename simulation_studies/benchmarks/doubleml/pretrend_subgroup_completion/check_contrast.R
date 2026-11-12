options(doubleml.pretrend.source_only=TRUE)
base <- 'DiD-BCF/simulation_studies/benchmarks/doubleml/pretrend_subgroup_completion'
raw_dir <- if (dir.exists(file.path(base,'raw'))) file.path(base,'raw') else 'DiD-BCF/.local_experiment_archive/intermediate/20261110_runtime/doubleml_pretrend_20261110/raw'
source(file.path(base,'source/DoubleML_pretrend.R'))
loadfit <- function(arm) {
 d<-read.csv(file.path(raw_dir,paste0('PT_hold_d1_r000_',arm,'.csv')))
 list(kk=d$k,att=d$estimate,se=d$se,V=as.matrix(d[,c('v1','v2','v3')]))
}
rows <- contrast_rows(loadfit('X1hi'),loadfit('X1lo'),'X1',0)
write.csv(finalize(rows,0,200,'canonical','PT_hold',1,'doubleml'),file.path(base,'contrast_R_reference.csv'),row.names=FALSE)
