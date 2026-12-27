---
title: AdCombB - Advertising Combinatorial Bandit Algorithm [part 1]
date: 2026-12-19 00:06:00 +0100
categories: [Optimization, Sponsored Search]
tags: [optimization]
author: mostafa
toc: true
comments: true
pin: true
math: true
description: This is the first post of a series of posts that is concerned with an implementation of a paper that discusses a combinatorial-bandit algorithm for the online joint bid-budget optimization of paid advertising campaigns.
---

## Intro

This is the first post of a series of posts that is concerned with an implementation of the following [paper](https://cdn.aaai.org/ojs/11888/11888-13-15416-1-2-20201228.pdf). In this post of the series I am concerned with an implementation of the ```optimize subroutine``` on page 2383.

## Business context

Imagine you are tasked with managing an ad account with 20k keywords and a daily budget of 100k. Your goal is to make sure that this budget is distributed across the keywords in a manner that maximizes revenue per click or profit per click thus total revenue or total profit accordingly that you achieve for your client.

## Implementation

```python
import numpy as np
import re

import jax.numpy as jnp
from jax import random
import jax

jax.version.__version_info__
```

### PNRGs in jax vs. numpy

[Jax](https://docs.jax.dev/en/latest/random-numbers.html#random-numbers-in-jax) way of handling 
random numbers that is different from [numpy](https://docs.jax.dev/en/latest/random-numbers.html#random-numbers-in-numpy).

```python
key = jax.random.PRNGKey(0)
```

A matrix is created with 20K rows which represent the keywords and 1K of columns which represent the discretization of the daily budget € 100 increments.

The cells of the matrix represent the maximum revenue / profit that can be achieved at each level of the budget increment. For demo purposes we choose to fill the matrix cells with random values.

```python
a = random.randint(key, (20_000, 1_000), 0, 100).astype('float32')
a = a.at[:,0].set(0)
```

```python
@jax.jit
def generate(a):
    mask = jnp.tril(jnp.ones((a.shape[0], a.shape[0])))
    mask = jnp.where(mask > 0, mask, jnp.nan)
    return mask*a
```

### AdCombB algorithm

```python
@jax.jit
def algo(i, initial_state):
    
    a, b, c, max_val_is = initial_state
    
    a_subsets = generate(a[i])
    r = jnp.flip(a_subsets, 1)
    r = jax.vmap(jnp.roll)(r, c)
    acc = generate(b[i-1]) + r
    max_val = jnp.nanmax(acc, axis=1)
    max_val_i = jnp.nanargmax(acc, axis=1)
    y = jnp.arange(a.shape[1]) 
    z = y - max_val_i
    b = jax.lax.dynamic_update_slice(b, max_val.reshape(1, max_val.shape[0]), (i, 0))
    max_val_is = jax.lax.dynamic_update_slice(max_val_is, max_val_i.reshape(1, max_val_i.shape[0]), (i, 0))
    
    return (a, b, c, max_val_is)
```

### Budget allocation algorithm

```python
@jax.jit
def allocate_budget(i, initial_state):
    
    allocation, M, m = initial_state
    j = a.shape[0] - i - 1
    m = jnp.where(j == a.shape[0]-1, m, zs[j, M])
    M = jnp.where(j == a.shape[0]-1, M, max_val_is[j, M])
    allocation = allocation.at[j].set(m)
    
    return (allocation, M, m)
```

### Solution

```python
b = jnp.zeros_like(a)
slice_to_insert = jax.lax.slice(a, (0, 0), (1, a.shape[1]))
b = jax.lax.dynamic_update_slice(b, slice_to_insert, (0, 0))
c = jnp.arange(a.shape[1]) + 1
max_val_is = jnp.zeros_like(a, dtype='int32')
initial_state = (a, b, c, max_val_is)
_, b, _, max_val_is = jax.lax.fori_loop(1, a.shape[0], algo, initial_state)
zs = jnp.arange(a.shape[1]) - max_val_is
M = max_val_is[a.shape[0], a.shape[1]]
m = zs[a.shape[0], a.shape[1]]
allocation = jnp.zeros(a.shape[0])
initial_state = (allocation, M, m)
budget_allocation,*_ = jax.lax.fori_loop(0, a.shape[0], allocate_budget, initial_state)
budget_allocation.sum()*100
```
