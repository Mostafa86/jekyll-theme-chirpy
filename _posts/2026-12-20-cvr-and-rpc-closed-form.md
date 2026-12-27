---
title: AdCombB - Advertising Combinatorial Bandit Algorithm [part 2]
date: 2026-12-20 00:06:00 +0100
categories: [Sponsored Search]
tags: []
author: mostafa
toc: true
comments: true
math: true
description: This is the second post of a series of posts that is concerned with an implementation of a paper that discusses a combinatorial-bandit algorithm for the online joint bid-budget optimization of paid advertising campaigns.
---

## Intro

This is the second post of a series of posts that is concerned with an implementation of the following [paper](https://cdn.aaai.org/ojs/11888/11888-13-15416-1-2-20201228.pdf). In this post of the series I am concerned with the implementation of separate models for estimating both revenue per click and conversion rate.

```python
import jax.numpy as jnp
from jax import random
import jax
import scipy
import numpy as np
from scipy import stats
import seaborn as sns
```

```python
N = 100000
KEY = random.PRNGKey(0)
KEY, *SUBKEYS = random.split(KEY, N + 1)
SUBKEYS = jnp.array(SUBKEYS) 
```

```python
clicks = jnp.array([200, 105, 300, 90, 135, 186, 225, 230, 245, 260, 300])
conversions = jnp.array([10, 5, 14, 5, 7, 9, 11, 17, 18, 19, 20])
revenue = jnp.array([200, 105, 300, 90, 135, 186, 215, 325, 350, 390, 410])
```

```python
@jax.jit
def invgamma_logpdf(x, a):
    return -(a+1) * jnp.log(x) - jax.scipy.special.gammaln(a) - 1.0/x
```

```python
@jax.jit
def norminvgamma_logpdf(xmu, xsigma2, a, b, v, m):
    
    # https://en.wikipedia.org/wiki/Normal-inverse-gamma_distribution
    
    t1 = 0.5 * (jnp.log(v) - jnp.log(2*jnp.pi*xsigma2))
    t2 = a*jnp.log(b)-jax.scipy.special.gammaln(a)
    t3 = -(a + 1)*jnp.log(xsigma2)
    t4 = -(2*b + v*(xmu-m)**2)/(2*xsigma2)

    return t1+t2+t3+t4
```

```python
@jax.jit
def norminvgamma_logpdf__(x, xsigma2, a, b, v, m):
    
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gamma.html
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.invgamma.html#scipy.stats.invgamma
    
    t1 = jax.scipy.stats.norm.logpdf(x, loc=m, scale=jnp.sqrt(xsigma2 / v))
    t2 = invgamma_logpdf(xsigma2/b, a=a) - jnp.log(b) # Scipy source code
    
    return t1 + t2
```

```python
def norminvgamma_logpdf_(x, xsigma2, a, b, v, m):
    
    # https://en.wikipedia.org/wiki/Normal-inverse-gamma_distribution
    
    t1 = scipy.stats.norm.logpdf(x, loc=m, scale=np.sqrt(xsigma2 / v))
    t2 = scipy.stats.invgamma.logpdf(xsigma2, a=a, scale=b)
    return t1 + t2
```

```python
@jax.jit
def norminvgamma_rvs(key, a, b, v, m):
    
    # https://en.wikipedia.org/wiki/Normal-inverse-gamma_distribution
    # https://github.com/google/jax/discussions/15155
    
    xsigma2 = ((1/random.gamma(key, a=a))*b)
    key, subkey = random.split(key)
    xmu = random.normal(subkey)*jnp.sqrt(xsigma2 / v)+m
    return jnp.array((xmu, xsigma2))
```

```python
def norminvgamma_rvs_(n, a, b, v, m):
    
    # https://en.wikipedia.org/wiki/Normal-inverse-gamma_distribution
    
    sigma2 = scipy.stats.invgamma.rvs(a=a, scale=b, size=n)
    x = scipy.stats.norm.rvs(loc=m, scale=np.sqrt(sigma2 / v), size=n)
    return np.vstack((x, sigma2)).transpose()
```

```python
@jax.jit
def rpc_model_update_parameters(xs, a_0, b_0, v_0, m_0):
        
    n = xs.shape[0]
    xbar = xs.mean()
    
    a_n = a_0 + n/2
    b_n = b_0 + 0.5*(jnp.sum((xs-xbar)**2) + (n*v_0*(xbar-m_0)**2/(v_0 + n)))
    m_n = (v_0*m_0+n*xbar)/(v_0+n)
    v_n = v_0 + n
    
    return a_n, b_n, v_n, m_n
```

```python
@jax.jit
def cvr_model_update_parameters(n, k, a_0, b_0):
    a_n = a_0+k
    b_n = b_0+n-k
    return a_n, b_n
```

## Solution

### Revenue per click (rpc)

```python
a = 1
b = 1
v = 1
m = 1
a, b, v, m = rpc_model_update_parameters(jnp.log(revenue/conversions), a, b, v, m)
N = 1000
KEY, *SUBKEYS = random.split(KEY, N + 1)
SUBKEYS = jnp.array(SUBKEYS)
posterior_sample = jax.vmap(norminvgamma_rvs, in_axes=(0, None, None, None, None))(SUBKEYS, a, b, v, m)
rpc = jnp.exp(posterior_sample[:, 0] + .5*posterior_sample[:, 1])
```

{%  picture_tag :id => 'rpc', :dark_version  => '/assets/charts/rpc-dark.png', :light_version => '/assets/charts/rpc-light.png' %}

### Conversion rate (cvr)

```python
a = 1
b = 1
a, b = cvr_model_update_parameters(clicks.sum(), conversions.sum(), a, b)
N = 1000
KEY, *SUBKEYS = random.split(KEY, N + 1)
SUBKEYS = jnp.array(SUBKEYS)
posterior_sample = jax.vmap(random.beta, in_axes=(0, None, None))(SUBKEYS, a, b)
```

{% picture_tag :id => 'cvr', :dark_version  => '/assets/charts/cvr-dark.png', :light_version => '/assets/charts/cvr-light.png' %}