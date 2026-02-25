library(ordinal)
library(stargazer)

# Data Import and Preparation
dat <- read.csv("~/Desktop/repo/srctables/data/data-ppom.csv")  

# Basic checks
stopifnot(!any(is.na(dat)))


dat$end_node <- factor(dat$end_node, ordered = TRUE, levels = 1:7)

dat$id_group   <- factor(dat$id_group)
dat$id_session <- factor(dat$id_session)


dat_enc <- dat

# Code treatment as a factor: 0 = zero-end (baseline), 1 = fair-end
dat_enc$treatment <- factor(dat_enc$treatment, levels = c(0, 1))#, labels = c("zero", "fair"))
# Round and Role as factors, Ensure the round variable is treated as a categorical factor
dat_enc$round <- factor(dat_enc$round, levels = c(1, 2), labels = c("R1", "R2"))
# whether group is made of strangers or not
dat_enc$strangers <- factor(dat_enc$strangers, levels = c(0, 1), labels = c("no-strangers", "strangers"))

dat_enc$sex_A <- factor(dat_enc$sex_A, levels = c("Male", "Female"))
dat_enc$sex_B <- factor(dat_enc$sex_B, levels = c("Male", "Female"))
                               

# Continuous → numeric z-scores

dat_enc$svo_A <- as.numeric(scale(dat_enc$svo_A))
dat_enc$svo_B <- as.numeric(scale(dat_enc$svo_B))

dat_enc$age_A <- as.numeric(scale(dat_enc$age_A))
dat_enc$age_B <- as.numeric(scale(dat_enc$age_B))


dat_enc$crt_A <- as.numeric(dat_enc$crt_A)
dat_enc$crt_B <- as.numeric(dat_enc$crt_B)
dat_enc$icrt_A <- as.numeric(dat_enc$icrt_A)
dat_enc$icrt_B <- as.numeric(dat_enc$icrt_B)




cl_model <- clm(
  end_node ~ treatment + round + strangers + age_A + age_B + sex_A + sex_B + svo_A + svo_B, 
  data=dat_enc, 
  link="logit", 
  threshold="flexible",
)

summary(cl_model)

## 2) Proportional-odds (parallel-slopes) checks -----------------------------
# Score tests in 'ordinal': per-predictor and overall departures
nt <- nominal_test(cl_model)   # non-PO (varying slopes)
st <- scale_test(cl_model)     # non-constant variance across cutpoints

cat("\n nominal_test (non-PO check)\n"); print(nt)
cat("\n scale_test (heteroskedasticity)\n"); print(st)



## 3) If PO is violated, fit a partial proportional-odds CLM ------------------
# Free (allow non-PO) any predictors flagged by nominal_test at alpha = 0.05
nt_df <- as.data.frame(nt)
violators <- rownames(nt_df)[!is.na(nt_df$'Pr(>Chi)') & nt_df$'Pr(>Chi)' < 0.05]

ppom <- clm(
            end_node ~ round + strangers + age_A + age_B + sex_A + sex_B+ svo_A + svo_B, 
            data = dat_enc, 
            link = "logit", 
            nominal = ~treatment
            )
print(summary(ppom))
cat("\nComparing proportional-odds CLM vs partial PO CLM (freeing: ",
    paste(violators, collapse=", "), ")\n", sep = "")
print(anova(cl_model, ppom))   # LR test; also compare AIC





ppom_wo_svo <- clm(end_node ~ round + strangers + age_A + age_B + sex_A + sex_B, 
                   data = dat_enc, 
                   link = "logit", 
                   nominal = ~treatment)
print(anova(ppom_wo_svo, ppom))  

# Look for empty or tiny cells
with(model.frame(ppom), addmargins(table(end_node, treatment)))

# Which coefficients are not estimable?
coef(ppom)                   # NA or absurd SEs in summary(ppom)
round(summary(ppom)$coefficients, 5)   # scan for NA/Inf


ppom_crt <- clm(
  end_node ~ round + strangers + age_A + age_B + sex_A + sex_B + crt_A + crt_B,
  data = dat_enc, 
  link = "logit", 
  nominal = ~treatment)
print(summary(ppom_crt))





