# Primary-only AUC ceiling for competing events under a Clayton model.
# time: observed follow-up in the same units as the prediction horizon.
# cause: 0 = censored, 1 = primary event, 2 = competing event.
# theta: finite, nonnegative Clayton parameters supplied by the user.
# theta = 0 gives independent latent event times.
# Requires independent subjects and independent right censoring.
# Controls include everyone without a primary event by the horizon.
# The ceiling corresponds to a score that can use the latent primary event time.
# See Supplement S3 for the grouped-time reconstruction and tie convention.

attainable_auc <- local({
  .gc_stop <- function(reason) stop(reason, call. = FALSE)
  .gc_logadd <- function(a, b) {
    z <- pmax(a, b)
    out <- z + log1p(exp(pmin(a, b) - z))
    out[is.infinite(z) & z < 0] <- -Inf
    out
  }
  .gc_gauss_cache <- new.env(parent = emptyenv())
  .gc_gauss <- function(n) {
    key <- as.character(n)
    if (exists(key, .gc_gauss_cache, inherits = FALSE)) return(get(key, .gc_gauss_cache))
    # Golub-Welsch Gauss-Legendre rule on [0,1]. Independent of Python's rule.
    off <- (1:(n - 1)) / sqrt(4 * (1:(n - 1))^2 - 1)
    jacobi <- matrix(0, n, n)
    jacobi[cbind(1:(n - 1), 2:n)] <- off
    jacobi[cbind(2:n, 1:(n - 1))] <- off
    eig <- eigen(jacobi, symmetric = TRUE)
    ii <- order(eig$values)
    out <- list(u = (eig$values[ii] + 1) / 2, w = eig$vectors[1, ii]^2)
    assign(key, out, .gc_gauss_cache)
    out
  }

  grouped_observed <- function(time, cause, horizon) {
    if (!is.numeric(time) || !is.numeric(cause) || !is.null(dim(time)) ||
        !is.null(dim(cause)) || !length(time) || length(time) != length(cause))
      .gc_stop('nonempty_equal_length_numeric_vectors')
    if (anyNA(time) || anyNA(cause) || any(!is.finite(time)) || any(time < 0) ||
        any(!cause %in% 0:2)) .gc_stop('finite_nonnegative_time_and_known_cause_0_1_2_required')
    if (!is.numeric(horizon) || length(horizon) != 1 || !is.finite(horizon) || horizon <= 0)
      .gc_stop('positive_finite_horizon_required')
    if (max(time) < horizon) .gc_stop('horizon_beyond_observed_support')
    times <- sort(unique(time))
    bin <- match(time, times)
    counts <- tabulate(bin, length(times))
    n1 <- tabulate(bin[cause == 1], length(times))
    n2 <- tabulate(bin[cause == 2], length(times))
    nc <- counts - n1 - n2
    risk <- length(time) - c(0, head(cumsum(counts), -1))
    den <- risk - n1 - n2
    preh <- times < horizon
    if (any(preh & nc > 0 & den <= nc)) .gc_stop('zero_censoring_survival_before_horizon')
    select <- n1 + n2 > 0 & times <= horizon
    if (!any(select)) .gc_stop('no_primary_cases')
    risk <- risk[select]; n1 <- n1[select]; n2 <- n2[select]
    d <- n1 + n2
    if (any(d >= risk)) .gc_stop('zero_event_survival_at_or_before_horizon')
    da <- -log1p(-d / risk)
    aa <- cumsum(da); ab <- c(0, head(aa, -1))
    survival <- exp(-aa); before <- exp(-ab)
    share <- n1 / d
    df <- before * (-expm1(-da))
    mu <- sum(share * df)
    if (!(mu > 0 && mu < 1)) .gc_stop('both_primary_cases_and_controls_required')
    list(survival = survival, a_before = ab, a_after = aa, da = da,
         p = share, primary_incidence = mu)
  }

  grouped_reconstruct <- function(observed, theta, nodes = 16L, tolerance = 2e-7,
                                  max_nodes = 2048L) {
    if (!is.numeric(theta) || length(theta) != 1 || !is.finite(theta) || theta < 0)
      .gc_stop('finite_nonnegative_theta_required')
    if (!is.numeric(nodes) || length(nodes) != 1 || !is.finite(nodes) || nodes != floor(nodes) ||
        nodes < 4 || !is.numeric(max_nodes) || length(max_nodes) != 1 ||
        !is.finite(max_nodes) || max_nodes != floor(max_nodes) || max_nodes < 2 * nodes)
      .gc_stop('nodes_integer_at_least_4_and_max_nodes_at_least_twice_nodes')
    if (!is.numeric(tolerance) || length(tolerance) != 1 || !is.finite(tolerance) || tolerance <= 0)
      .gc_stop('positive_finite_tolerance_required')
    p <- observed$p; da <- observed$da
    margins <- lapply(list(p, 1 - p), function(share) {
      if (theta == 0) return(-cumsum(share * da))
      inc <- theta * observed$a_after + log(-expm1(-theta * da)) + log(share)
      logb <- numeric(length(share)); current <- 0
      for (i in seq_along(share)) {
        current <- .gc_logadd(current, inc[i]); logb[i] <- current
      }
      -logb / theta
    })
    ll1 <- margins[[1]]; ll2 <- margins[[2]]
    l1 <- exp(ll1); l2 <- exp(ll2)
    if (any(l1 <= 0) || any(l2 <= 0)) .gc_stop('latent_margin_underflow')
    if (theta == 0) rebuilt <- exp(ll1 + ll2) else {
      b1 <- -theta * ll1; b2 <- -theta * ll2
      bsum <- .gc_logadd(b1, b2)
      logtotal <- bsum + log1p(-exp(-bsum))
      small <- pmax(b1, b2) < 500
      logtotal[small] <- log1p(expm1(b1[small]) + expm1(b2[small]))
      rebuilt <- exp(-logtotal / theta)
    }
    compatibility <- max(abs(rebuilt - observed$survival))
    if (compatibility > 2e-8) .gc_stop('copula_reconstruction_precision')
    lp <- c(0, head(ll1, -1))
    masses <- exp(lp) * (-expm1(ll1 - lp))
    ix <- which(masses > 0)
    mu <- observed$primary_incidence
    previous <- NULL; converged <- FALSE
    while (nodes <= max_nodes) {
      rule <- .gc_gauss(nodes)
      frac <- -expm1(ll1[ix] - lp[ix])
      h <- -lp[ix] - log1p(-outer(frac, rule$u))
      dh <- h + lp[ix]
      share <- p[ix]
      if (any(share <= 0)) .gc_stop('primary_mass_without_primary_hazard')
      if (theta == 0) a <- observed$a_before[ix] + dh / share else {
        delta <- theta * h + log(-expm1(-theta * dh)) - log(share)
        a <- .gc_logadd(theta * observed$a_before[ix], delta) / theta
      }
      q <- exp((theta + 1) * (h - a))
      if (any(!is.finite(q)) || max(q) > 1 + 2e-8) .gc_stop('invalid_fitted_posterior')
      q <- pmin(q, 1)
      mass <- as.vector(outer(masses[ix], rule$w)); qq <- as.vector(q)
      cases <- mass * qq
      computed_mu <- sum(cases)
      ranking <- (sum(cases * as.vector(exp(-h))) - mu^2 / 2) / (mu * (1 - mu))
      score <- c(0, qq); weights <- c(tail(l1, 1), mass)
      oo <- order(score); score <- score[oo]; weights <- weights[oo]
      cw <- cumsum(weights) - weights; cq <- cumsum(weights * score) - weights * score
      ee <- 2 * sum(weights * (score * cw - cq))
      oracle <- .5 + ee / (4 * mu * (1 - mu))
      value <- c(ranking, oracle, computed_mu)
      change <- if (is.null(previous)) Inf else max(abs(value - previous))
      if (!is.null(previous) && change <= tolerance && abs(computed_mu - mu) <= tolerance) {
        converged <- TRUE; break
      }
      previous <- value; nodes <- nodes * 2L
    }
    if (!converged) .gc_stop('quadrature_precision_not_reached')
    if (!(oracle >= .5 - 1e-7 && oracle <= 1 + 1e-7 && ranking >= -1e-7 &&
          ranking <= oracle + 5 * tolerance)) .gc_stop('inadmissible_auc')
    oracle
  }

  function(time, cause, horizon, theta) {
    if (!is.numeric(theta) || !is.null(dim(theta)) || !length(theta) ||
        any(!is.finite(theta)) || any(theta < 0)) {
      stop("theta must be a nonempty vector of finite, nonnegative numbers.", call. = FALSE)
    }
    observed <- grouped_observed(time, cause, horizon)
    ceiling <- vapply(theta, function(value) {
      grouped_reconstruct(observed, value)
    }, numeric(1))
    data.frame(theta = theta, ceiling = ceiling)
  }
})
