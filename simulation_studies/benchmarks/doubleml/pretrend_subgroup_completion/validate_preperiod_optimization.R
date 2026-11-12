options(doubleml.pretrend.source_only=TRUE,doubleml.pretrend.strict=TRUE)
base <- 'DiD-BCF/simulation_studies/benchmarks/doubleml/pretrend_subgroup_completion'
source(file.path(base,'source/DoubleML_pretrend.R'))
records<-list()
for(name in c('PT_conditional_d3_r7','PT_violation_het20_d1_r21','PT_violation_het40_d3_r54')) {
 d<-read.csv(paste0('/tmp/',name,'.csv'));d$first_treat_period[!is.finite(d$first_treat_period)]<-0
 tr<-truth_of(d)
 for(arm in c('X1hi','X2lo')) {
  keep<-if(arm=='X1hi') d$X_1>.5 else d$X_2<=tr$cut[1]
  sd<-d[keep,];xf<-if(arm=='X1hi') XF_NO1 else XF_ALL
  seed<-20261110;set.seed(seed);tic<-proc.time()[3];a<-fit_pre(sd,xf);full_time<-proc.time()[3]-tic
  set.seed(seed);tic<-proc.time()[3];b<-fit_pre(sd[sd$time<=min(sd$first_treat_period[sd$first_treat_period>0]),],xf);short_time<-proc.time()[3]-tic
  stopifnot(identical(a$kk,b$kk),max(abs(a$att-b$att))<1e-12,max(abs(a$V-b$V))<1e-12)
  records[[length(records)+1]]<-data.frame(panel=name,arm=arm,estimate_difference=max(abs(a$att-b$att)),covariance_difference=max(abs(a$V-b$V)),full_seconds=full_time,short_seconds=short_time)
  cat('PASS',name,arm,full_time,short_time,'\n');flush.console()
 }
}
write.csv(do.call(rbind,records),file.path(base,'preperiod_optimization_validation.csv'),row.names=FALSE)
