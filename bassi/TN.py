#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Nov 25 09:47:16 2025

@author: jac
"""

from numpy import array, sqrt
from numpy import abs as np_abs
from numpy import sum as np_sum 
from scipy.stats import truncnorm, norm
from scipy.optimize import minimize

from .plotfrozen import PlotFrozenDist

def PlotTN( mu, sig, a, b):
    al, be = (a - mu)/sig, (b - mu)/sig
    tn = truncnorm( a=al, b=be, loc=mu, scale=sig)
    ax = PlotFrozenDist(tn)
    ax.set_title("Mean= %4.2f, std= %.4f" % tn.stats())
    return tn, ax

def StatsTN( mu, sig, a, b):
    """Returns the mean and variance of the TN( mu, sig, a, b)."""
    return truncnorm.stats( (a - mu)/sig, (b - mu)/sig, loc=mu, scale=sig )

class OptTN:
    def __init__( self, mn, var, a, b):
        self.mn = mn
        self.var = var
        self.a = a
        self.b = b
        self.obj = array([mn,var])
        ### initial guess
        self.mu = mn
        self.sig = sqrt(var)
    
    def CurrentStats(self):
        al, be = (self.a - self.mu)/self.sig, (self.b - self.mu)/self.sig
        return truncnorm( a=al, b=be, loc=self.mu, scale=self.sig).stats()
        
    def Obj2( self, x):
        mu, sig = x
        return np_sum(np_abs(array(truncnorm.stats( (self.a - mu)/sig, (self.b - mu)/sig, 
                    loc=mu, scale=sig )) - self.obj))

    def Obj1( self, mu):
        sig = self.sig
        return np_sum(np_abs(array(truncnorm.mean( (self.a - mu)/sig, (self.b - mu)/sig, 
                    loc=mu, scale=sig )) - self.mn))
    
    def Plot( self, color='k', ax=None):
        al, be = (self.a - self.mu)/self.sig, (self.b - self.mu)/self.sig
        tn = truncnorm( a=al, b=be, loc=self.mu, scale=self.sig)
        mean, v = tn.stats()
        std = sqrt(v)
        ax = PlotFrozenDist( tn, color=color, ax=ax)
        ax.set_title(r"$\mu$=%4.2f, $\sigma$= %.4f, Mean= %4.2f, std= %.4f" % 
                     (self.mu, self.sig, mean, std) )
        return tn, ax        
    
    def Opti2(self, info=False):
        if info:
            tn, ax = self.Plot()
        stats = self.CurrentStats()
        if not all(stats == self.obj):
            self.res = minimize( self.Obj2, x0=[self.mu, self.sig])
            self.mu, self.sig = self.res.x
        else:
            self.res = "No optimization needed."
        if info:
            print(self.res)
            self.Plot( color="blue", ax=ax)
        return self.mu, self.sig

    def Opti1(self, info=False):
        if info:
            tn, ax = self.Plot()
        mu, sig = self.CurrentStats()
        if mu != self.mn:
            self.res = minimize( self.Obj1, x0=[self.mu])
            self.mu = self.res.x[0]
        else:
            self.res = "No optimization needed."
        if info:
            print(self.res)
            self.Plot( color="blue", ax=ax)
        return self.mu, self.sig

def GetMuSig( a, b, mn, var=None, plot=False):
    """Get the required mu and sigma for a truncated normal in [a,b]
       for a desired mean mn.  Sigma is fixed to 2 * ((b - a))**2
       for good results.
       
       Returns mu and sig.
    """
    var = 2 * ((b - a)/4)**2 #add Rodrigo /4, original: 2 * ((b - a))**2
    optn = OptTN(mn=mn, var=var, a=a, b=b)
    optn.Opti1(info=plot)
    return optn.mu, optn.sig


if __name__ == "__main__":

    ### Truncation interval
    a, b = -0.0804, 0.4
    ### Desired mean and variance
    mn = 0.0
    mu, sig = GetMuSig( a, b, mn, plot=True)
    print("mu= %f, sig= %f" % (mu,sig))
#    mu, sig = GetMuSig( -0.1, 0.1, mn, plot=True)
#    print("mu= %f, sig= %f" % (mu,sig))
#    PlotTN( mu, sig, a, b)
#    mu, sig = GetMuSig(a, b, mn=0.0)
    
#    from scipy.stats import truncnorm

#    al, be = (a - mu)/sig, (b - mu)/sig
#    mean = truncnorm.mean(al, be, loc=mu, scale=sig)
    
 #   print("Mean truncada:", mean)
 
#    d_s_mu0, _ = GetMuSig(    a=-0.0804,    b=0.1,    mn=0.0)

 #   d_d_mu0, _ = GetMuSig(
  #  a=-0.0804,
  #  b=0.4,
  #  mn=0.0
  #  )

   # print(d_s_mu0)
    #print(d_d_mu0)

