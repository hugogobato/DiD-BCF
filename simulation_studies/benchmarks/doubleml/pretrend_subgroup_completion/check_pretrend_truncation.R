options(doubleml.pretrend.source_only=TRUE,doubleml.pretrend.strict=TRUE)
source('DiD-BCF/simulation_studies/benchmarks/doubleml/pretrend_subgroup_completion/source/DoubleML_pretrend.R')
d<-read.csv('/tmp/doubleml_pilot_panels/PT_hold_d1_r0.csv');d$first_treat_period[!is.finite(d$first_treat_period)]<-0
d<-d[d$X_1>.5,]
set.seed(20261110);a<-fit_pre(d,XF_NO1)
set.seed(20261110);b<-fit_pre(d[d$time<=min(d$first_treat_period[d$first_treat_period>0]),],XF_NO1)
print(list(kk=a$kk,estimate_max_difference=max(abs(a$att-b$att)),covariance_max_difference=max(abs(a$V-b$V)),se_max_difference=max(abs(a$se-b$se))))
