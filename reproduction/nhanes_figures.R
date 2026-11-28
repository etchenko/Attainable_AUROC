# Fit diagnostics for Supplement S5.
args <- commandArgs(trailingOnly = TRUE)
diag <- read.csv(args[1])
d <- read.csv(args[2])
target <- args[3]

draw_fit <- function() {
  par(mfrow=c(1,2),mar=c(4.3,4.4,2.2,.7),family='sans',las=1,cex=.88)
  colors <- c('#2463a6','#c55b20','#38845d','#8256a1')
  groups <- c('age40_49','age50_59','age60_69','age70_79')
  for (cause in 1:2) {
    plot(0,0,type='n',xlim=c(0,120),ylim=c(0,if(cause==1).13 else .28),bty='l',
         xlab='Recorded-month horizon',ylab='Cumulative mortality incidence',
         main=if(cause==1)'A. Heart/cerebrovascular death' else 'B. Competing death')
    for (j in 1:4) {
      d <- diag[diag$group==groups[j] & diag$cause==cause,]
      lines(d$month,d$observed,col=colors[j],lwd=1.8)
      points(d$month,d$observed,col=colors[j],pch=16,cex=.5)
      lines(d$month,d$fitted,col=colors[j],lwd=1.5,lty=2)
    }
    if(cause==1) legend('topleft',c('40-49','50-59','60-69','70-79'),col=colors,lty=1,bty='n',cex=.78)
    else legend('topleft',c('Observed weighted incidence','Fitted conditional model'),
                col='gray30',lty=c(1,2),bty='n',cex=.72)
  }
}
pdf(file.path(target, 'nhanes-model-fit.pdf'), width = 7.5, height = 3.8, useDingbats = FALSE)
draw_fit()
invisible(dev.off())

cols <- c('#176B87', '#A64B20')
shapes <- c(16, 17)
pdf(file.path(target,'nhanes3-weak-fit.pdf'),width=7.2,height=6.2,family='serif',pointsize=11)
par(mfrow=c(2,2),mar=c(3.5,4,2.1,1),mgp=c(2.4,.7,0),las=1,bty='l')
for(type in c('phase','age'))for(j in 1:2){
 groups <- if(type=='phase')c('phase1','phase2') else c('age70_74','age75_79')
 labels <- if(type=='phase')c('1988-1991','1991-1994') else c('70-74','75-79')
 letter <- c('A','B','C','D')[(type=='age')*2+j]
 plot(NA,xlim=c(0,276),ylim=c(0,if(j==1).5 else .65),xlab='Recorded follow-up month',ylab='Cumulative incidence',xaxt='n',
      main=paste(letter,if(j==1)'Primary mortality' else 'Competing mortality',if(type=='phase')'by phase' else 'by age'))
 axis(1,at=c(0,60,120,180,240,276),labels=c('0','60','120','180','240','276'),cex.axis=.85)
 for(k in 1:2){
  v <- d[d$lower==70 & d$group==groups[k] & d$cause==j,]
  lines(v$month,v$observed,col=cols[k],pch=shapes[k],type='b',lwd=1.2)
  lines(v$month,v$fitted,col=cols[k],lty=2,lwd=1.2)
 }
 legend('topleft',labels,col=cols,pch=shapes,bty='n',cex=.8)
}
invisible(dev.off())
