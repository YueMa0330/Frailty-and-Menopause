# Table S4 and Figure S4. Invoke via competing.py with a temporary panel.
out <- file.path(Sys.getenv('STUDY_OUTPUT'), 'diagnostics')
suppressPackageStartupMessages(library(survival))
suppressPackageStartupMessages(library(cmprsk))
root <- Sys.getenv('MENOPAUSE_ROOT')
folder <- file.path(root, 'derived')
readcols <- function(file, types) {
  file <- file.path(folder, file)
  h <- names(read.csv(file, nrows = 0, fileEncoding = 'UTF-8-BOM'))
  stopifnot(all(names(types) %in% h))
  cols <- setNames(rep('NULL',length(h)),h)
  cols[names(types)] <- types
  read.csv(file, colClasses=cols, na.strings=c('','NA','nan'), fileEncoding='UTF-8-BOM')
}
normalize_id <- function(id,cohort) {
  id <- sub('\\.0$', '', trimws(id))
  i <- cohort=='CHARLS' & grepl('^[0-9]+$',id)
  id[i] <- sprintf('%012.0f', as.numeric(id[i]))
  i <- cohort=='HRS' & grepl('^[0-9]+$',id)
  id[i] <- sprintf('%09.0f', as.numeric(id[i]))
  id
}
fi <- readcols('multicohort_fi_panel_v4.csv', c(cohort='character',pid='character',wave_std='numeric',
                agey_std='numeric',fi='numeric',hearte_def='numeric',stroke_def='numeric',diabe_def='numeric'))
cohorts <- c('HRS','ELSA','CHARLS')
fi <- subset(fi, cohort %in% cohorts & fi>=0 & fi<=1 & !is.na(agey_std) & !is.na(wave_std))
fi$pid <- normalize_id(fi$pid,fi$cohort)
fi <- fi[order(fi$cohort,fi$pid,fi$wave_std),]
first <- fi[!duplicated(fi[c('cohort','pid')]),]
thresholds <- tapply(first$fi, first$cohort, median)
first <- subset(first,agey_std>40 & agey_std<=95)
link <- read.csv(commandArgs(trailingOnly=TRUE)[1],colClasses=c(id='character'))
link$pid <- normalize_id(link$id,link$cohort)
link$wave_std <- link$wave
# Require the wave of the first valid FI to be present in the linked panel.
keys <- c('cohort','pid','wave_std')
stopifnot(!anyDuplicated(link[keys]),!anyDuplicated(fi[keys]))
base <- merge(first,link,by=keys)
print(table(base$cohort))
base$high <- as.integer(base$fi > thresholds[base$cohort])
base$index <- base$year
base$death_year[base$death_year>2020] <- NA_real_
base <- subset(base,is.na(death_year) | death_year>index)
# Prior reports in the linked panel are retained in the exclusion screen.
observed <- merge(link,base[c('cohort','pid','index','high')],by=c('cohort','pid'))
observed <- observed[order(observed$cohort,observed$pid,observed$year),]
stopifnot(all(observed$year<=2020))
print(thresholds)
print(table(base$cohort))
# AJ jump estimator, right-continuous, risk sets immediately before each time.
aj <- function(t,status) {
  jump <- sort(unique(t))
  risk <- vapply(jump, function(x) sum(t>=x), numeric(1))
  events <- vapply(jump, function(x) sum(t==x & status==1), numeric(1))
  deaths <- vapply(jump, function(x) sum(t==x & status==2), numeric(1))
  s <- c(1,cumprod(1-(events+deaths)/risk))
  f <- c(0,cumsum(head(s,-1)*events/risk))
  # Independent check using survival's multistate estimator.
  type <- factor(status,levels=0:2,labels=c('censored','endpoint','death'))
  ref <- survfit(Surv(t,type)~1,se.fit=FALSE)
  stopifnot(isTRUE(all.equal(f[-1],as.numeric(ref$pstate[,'endpoint']),tolerance=1e-9)))
  year <- 0:max(10,max(t))
  values <- f[findInterval(year,jump)+1]
  values[year>max(t)] <- NA_real_
  data.frame(year=year,n_risk=vapply(year,function(x)sum(t>=x),numeric(1)),cif=values,
             competing_deaths=vapply(year,function(x)sum(t<=x & status==2),numeric(1)),
             events=vapply(year,function(x)sum(t<=x & status==1),numeric(1)))
}
results <- list()
curves <- list()
for (coh in cohorts) {
  obs <- observed[observed$cohort==coh,]
  for (endpoint in c('cvd','stroke','diabetes')) {
    vars <- switch(endpoint,cvd=c('heart','stroke'),stroke='stroke',diabetes='diabetes')
    positive <- rowSums(obs[vars]==1,na.rm=TRUE)>0
    # Include participants with no documented positive before/at study entry.
    prevalent <- unique(obs$pid[positive & obs$year<=obs$index])
    info <- base[base$cohort==coh & !base$pid %in% prevalent,]
    # A later interview contributes ascertainment when at least one item was available.
    hasitem <- rowSums(!is.na(obs[vars]))>0
    contact <- obs[hasitem & obs$year>=obs$index,]
    contact <- contact[!duplicated(contact$pid,fromLast=TRUE),]
    event <- obs[positive & obs$year>obs$index,]
    event <- event[!duplicated(event$pid),]
    last <- contact$year[match(info$pid,contact$pid)]
    te <- event$year[match(info$pid,event$pid)]
    td <- info$death_year
    last[is.na(last)] <- info$index[is.na(last)]
    te[is.na(te)] <- Inf
    td[is.na(td)] <- Inf
    for (scheme in c('A_interview_bounded','B_death_extended')) {
      # A ends at the last observed endpoint assessment. B extends to a recorded
      # death when present. Event reports in the death year take precedence.
      stop_year <- if (scheme=='A_interview_bounded') pmin(te,td,last) else ifelse(is.finite(td),pmin(te,td),pmin(te,last))
      elapsed <- stop_year-info$index
      status <- ifelse(te<=stop_year,1L,ifelse(td<=stop_year,2L,0L))
      use <- is.finite(elapsed) & elapsed>0
      t <- elapsed[use]
      s <- status[use]
      h <- info$high[use]
      stopifnot(length(h)==length(t), !anyNA(h),all(t>0))
      cs <- coxph(Surv(t,s==1L)~h,ties='breslow')
      fg <- crr(t,s,cov1=matrix(h,ncol=1),failcode=1,cencode=0,gtol=1e-8,maxiter=30)
      stopifnot(fg$converged,all(is.finite(c(cs$coef,cs$var,fg$coef,fg$var))))
      interval <- function(fit) exp(as.numeric(fit$coef)+c(0,-1,1)*qnorm(0.975)*sqrt(as.numeric(fit$var)))
      ci <- interval(cs)
      fi_ci <- interval(fg)
      tag <- data.frame(cohort=coh,outcome=endpoint,scheme=scheme)
      a <- aj(t[h==0],s[h==0])
      b <- aj(t[h==1],s[h==1])
      curves[[length(curves)+1]] <- data.frame(cohort=coh,outcome=endpoint,scheme=scheme,tier='low',a)
      curves[[length(curves)+1]] <- data.frame(cohort=coh,outcome=endpoint,scheme=scheme,tier='high',b)
      stopifnot(a$n_risk[10]>0,b$n_risk[10]>0)
      results[[length(results)+1]] <- cbind(tag,data.frame(n=length(t),events=sum(s==1),competing_deaths=sum(s==2),
          cox_hr=ci[1],cox_ci_low=ci[2],cox_ci_high=ci[3],fg_shr=fi_ci[1],fg_ci_low=fi_ci[2],fg_ci_high=fi_ci[3],
          fi_median=as.numeric(thresholds[coh]),n_low=sum(h==0),n_high=sum(h==1),
          cif_low_9y=a$cif[10],cif_high_9y=b$cif[10],n_risk_low_9y=a$n_risk[10],n_risk_high_9y=b$n_risk[10],
          events_9y=a$events[10]+b$events[10],deaths_9y=a$competing_deaths[10]+b$competing_deaths[10],
          last_interview_year=max(obs$year),last_death_year=max(info$death_year,na.rm=TRUE)))
      cat(coh,endpoint,scheme,length(t),sum(s==1),sum(s==2),round(ci[1],3),round(fi_ci[1],3),'\n')
    }
  }
}
res <- do.call(rbind,results)
cif <- do.call(rbind,curves)
stopifnot(nrow(res)==18, all(complete.cases(res)), all(res$n==res$n_low+res$n_high))
write.csv(res,file.path(out,'S4.csv'),row.names=FALSE)
write.csv(subset(cif,year<=10),file.path(out,'S4_cif.csv'),row.names=FALSE,na='')
write.csv(subset(cif,n_risk>0),file.path(out,'S4_cif_steps.csv'),row.names=FALSE)
