import numpy as np
import matplotlib.pyplot as plt
import scipy 
import random
from scipy.optimize import curve_fit

#This file mainly consists of functions needed to do every given task.
#Next to every function, a brief introduction is given about it's variables, returns and purpose
#below You will find a quick example of it's usage (commented out)

#Most functions which transform paths take and give not only an array but also a set. The two lists contain the same information
#The array is used for computations, since set-searching is very quick in python, the set list is used for the set 

#n and D are very commonly used, they describe the length of a SAW, D is the DImension 

######################################################################################

def random_dir(x):  #Gives a random integer up to x
    return random.randrange(0,x,1)

def linear(x,a,b): #linear-fit-function
    return a*x+b

def slice_path(array,set,end): #For the reptation algorithm later. Slices
    if end == 'left':
        byebye = array[0,:]
        array = array[1:,:]
        set.remove(str(byebye))
    elif end == 'right':
        byebye = array[-1,:]
        array = array[:-1,:]
        set.remove(str(byebye))
    return array, set

def quick2Dplot(array): #useful for bugfixing
    fig,ax = plt.subplots()
    ax.grid()
    x = array[:,0]
    y = array[:,1]
    ax.plot(x,y)
    plt.show()

def generate_all_steps(D):
    list = np.zeros((2*D,D))
    for i in range(D):
        list[2*i,i] = 1
        list[2*i+1,i] = -1
    return list

#####################################################################################
def generate_rw(D,N): #normal RW, simple stuff

    path_array = np.zeros((1,D))

    n = 0

    while n < N:

        all_new_sites = generate_all_steps(D)

        for i in range(2*D):
            all_new_sites[i,:] = all_new_sites[i,:] + path_array[-1,:] 


        result = random_dir(2*D)
        new_site = all_new_sites[int(result),:]


        path_array = np.append(path_array,[new_site],axis=0)

        n = n+1
        

    #print(path_array)
    #print(path_set)
    return(path_array)

#################################################################################

def generate_sarw(D,N,want_set = False): #here N counts the number of steps: SAW

    path_array = np.zeros((1,D))
    path_set = {str(np.zeros((D)))}

    n = 0

    while n < N:
        
        #print(path_array[-1])

        all_new_sites = generate_all_steps(D)

        for i in range(2*D):
            all_new_sites[i,:] = all_new_sites[i,:] + path_array[-1,:] 

        possible_indices = np.array([])
        for i in range(2*D):
            if str(all_new_sites[i,:]) not in path_set:
                possible_indices = np.append(possible_indices,np.array([i]))

        if len(possible_indices) > 0:
            result = random_dir(possible_indices.size)
            new_site = all_new_sites[int(possible_indices[result]),:]

            path_array = np.append(path_array,[new_site],axis=0)
            path_set.add(str(new_site))

            n = n+1
        else:
            print('failed at:')
            print(n)
            n = N

    if want_set == False:
        return path_array
    else:
        return path_array, path_set

##################################################################################



def generate_sarw_biased(D,N,want_set = False): #Returns a biased SAW with its weights

    path_array = np.zeros((1,D))
    path_set = {str(np.zeros((D)))}
    weight = np.array([])
    n = 0

    while n < N:

        all_new_sites = generate_all_steps(D)

        for i in range(2*D):
            all_new_sites[i,:] = all_new_sites[i,:] + path_array[-1,:] 

        possible_indices = np.array([])
        for i in range(2*D):
            if str(all_new_sites[i,:]) not in path_set:
                possible_indices = np.append(possible_indices,np.array([i]))

        n_possible = len(possible_indices)

        weight = np.append(weight,np.array([n_possible/(2*D-1)]))

        if n_possible > 0:
            result = random_dir(possible_indices.size)
            new_site = all_new_sites[int(possible_indices[result]),:]

            path_array = np.append(path_array,[new_site],axis=0)
            path_set.add(str(new_site))

            n = n+1
        else:
            print('failed at:')
            print(n)
            n = N

    if want_set == False:
        return path_array, weight
    else:
        return path_array, path_set, weight

#####################################################################################

def avg_char_size(D,n,N): #Returns the average distance between endpoints for N attempts of n-long SAWs in D-dims 

    res = np.array([])
    res_err = np.array([])

    attempt = 0

    while attempt < N:
        path = generate_sarw(D,n)
        length, dimension = path.shape
        #print(length)

        attempt +=1 

        if length > n:


            start = path[0,:]
            end = path[-1,:]
            distance = start-end
            R_2 = np.sum(distance*distance)
            res = np.append(res,np.array([R_2]))    

    print('successful attempts:')
    print(res.size)

    mu = int(np.sum(res))/N
    sigma = np.sqrt(int(np.sum((res-mu)**2))/(N-1)/N)

    return mu, sigma

###################################################################################


def avg_char_size_biased(D,n,N): #Samples over N attemps at creating an n-step-path in D dimensions

    res = np.array([])
    W = np.array([])
    res_err = np.array([])

    attempt = 0

    while attempt < N:
        path, weights = generate_sarw_biased(D,n)
        length, dimension = path.shape
        #print(length)

        attempt +=1 

        if length > n:


            start = path[0,:]
            end = path[-1,:]
            distance = start-end
            R_2 = np.sum(distance*distance)
            weights_prod = np.prod(weights)
            

            res = np.append(res,np.array([R_2]))    
            W = np.append(W, np.array([weights_prod]))


    print('successful attempts:')
    print(res.size)
    N_sum = res.size

    mu = np.sum(res*W)/np.sum(W)
    sigma = np.sqrt(int(np.sum(W*(res-mu)**2))/(np.sum(weights)-1)/np.sum(weights))
    
    mu_biased = np.sum(res)/N_sum
    sigma_biased = np.sqrt(int(np.sum((res-mu)**2))/(N_sum-1)/N_sum)

    return mu, sigma, mu_biased, sigma_biased

###################################################################################

def reptations(array, set, times): #Implements the reptation algorithm. Takes a path and applies the algorithm "times"-times

    path_array = array
    path_set = set
    n,D = path_array.shape

    for i in range(times):

        dir = random_dir(2)


        if dir == 0:
            print('to the right')

            all_new_sites = generate_all_steps(D)

            for i in range(2*D):
                all_new_sites[i,:] = all_new_sites[i,:] + path_array[-1,:] 

            possible_indices = np.array([])
            for i in range(2*D):
                if str(all_new_sites[i,:]) not in path_set:
                    possible_indices = np.append(possible_indices,np.array([i]))

            if len(possible_indices) > 0:
                result = random_dir(possible_indices.size)
                new_site = all_new_sites[int(possible_indices[result]),:]
                

                path_array = np.append(path_array,[new_site],axis=0)
                path_set.add(str(new_site))

                path_array, path_set = slice_path(path_array, path_set, 'left')

            else:
                print('nothing happened!')


        else:
            print('to the left')

            all_new_sites = generate_all_steps(D)

            for i in range(2*D):
                print(i)
                all_new_sites[i,:] = all_new_sites[i,:] + path_array[0,:] 

            possible_indices = np.array([])
            for i in range(2*D):
                if str(all_new_sites[i,:]) not in path_set:
                    possible_indices = np.append(possible_indices,np.array([i]))

            #print(all_new_sites)
            if len(possible_indices) > 0:
                result = random_dir(possible_indices.size)
                new_site = all_new_sites[int(possible_indices[result]),:]
                
                #print(new_site)

                path_array = np.append([new_site],path_array,axis=0)
                path_set.add(str(new_site))

                path_array, path_set = slice_path(path_array, path_set, 'right')

            else:
                print('nothing happened!') #The algorithm is only attempted, not forced. The path therefore may stay the same.

    return path_array, path_set

####################################################################################

def kinkable(array,set): #For the Kink-jump algorithm. Checks for all kinkable sites
    path_array = array
    path_set = set

    N,D = path_array.shape
    res = np.array([])

    for i in range(1,N-1):
        site = path_array[i,:]
        leftsite = path_array[i-1,:]
        rightsite = path_array[i+1,:]

        diff1 = (site-leftsite) #vectors to the two neighbouring sites
        diff2 = (rightsite-site) 

        if np.sum(diff1*diff2) == 0:  #checks for orthogonality
            othersite = leftsite + diff2 
            if str(othersite) not in path_set:
                
                res = np.append(res,np.array([i]))

    return res #returns a list of all kinkable sites

#########################################################################################

def Kinkjump(array,set,times): #Implements the Kinkjump algorithm n-times
    path_array = array
    path_set = set
    is_kinkable = kinkable(path_array,path_set)
    if is_kinkable.size > 0:
    
        for i in range(times):
            is_kinkable = kinkable(path_array,path_set)
            n_possible = is_kinkable.size

            result = random_dir(is_kinkable.size)
            r = int(is_kinkable[result])

            site = path_array[r,:]
            path_set.remove(str(site))
            leftsite = path_array[r-1,:]
            rightsite = path_array[r+1,:]

            diff1 = (site-leftsite) #vectors to the neighbouring sites
            diff2 = (rightsite-site) 

            othersite = leftsite + diff2
            path_array[r,:] = othersite
            path_set.add(str(othersite))

        return path_array, path_set
    else:
        print('no kinks!') #The algorithm is only attempted, not forced. The path therefore may stay the same.
        return path_array, path_set

########################################################################################

def generate_pivot(array,k,degs,dims = (0,1)): #Takes a path and breaks it in two at site k.
                                               #degs and dims then specify the rotation
    k = k+1                                    #The two paths are returned. not reassembled but transformed
    (dim1,dim2) = dims
    path_array = array
    #path_set = set
    n,D = path_array.shape

    left_branch, right_branch = path_array[:k,:], path_array[k:,:]

    print('before:')
    print(left_branch, right_branch)

    middle = right_branch[0,:]*1

    for i in range(n-k):
        right_branch[i,:] = right_branch[i,:] - middle

    #print(right_branch)
        
    if degs == 1: #1, 2, 3 means 90, 180, 270.
        for i in range(n-k):
            right_branch[i,dim1] = right_branch[i,dim2]*1 + right_branch[i,dim1]*1
            right_branch[i,dim2] = right_branch[i,dim1]*1-right_branch[i,dim2]*1
            right_branch[i,dim1] = right_branch[i,dim2]*1-right_branch[i,dim1]*1 

    elif degs == 2:
        right_branch = -right_branch*1
        
    elif degs == 3:
        for i in range(n-k):
            right_branch[i,dim1] = right_branch[i,dim2] + right_branch[i,dim1]
            right_branch[i,dim2] = right_branch[i,dim1]-right_branch[i,dim2]
            right_branch[i,dim1] = right_branch[i,dim2]-right_branch[i,dim1] 
        right_branch = -right_branch*1

    for i in range(n-k):
        right_branch[i,:] = right_branch[i,:]*1 +middle

    return left_branch, right_branch #returns the two transformed halves

###############################################################################

def pivot(array, path_set): #Implements the pivot algorithm once.

    path_array = array*1

    n,D = path_array.shape
    k = random_dir(n-2)+1
    dim1 = random_dir(D)
    dim2 = random_dir(D-1)
    dim2 = (1+dim2+dim1) % D 
    degs = 1+random_dir(3)
    dims = (dim1,dim2)

    left_path, right_path = generate_pivot(path_array, k, degs, dims) 

    left = {'left'}
    right = {'right'}

    for i in range(k+1):
        left.add(str(left_path[i,:]))
    for i in range(n-k-1):
        right.add(str(right_path[i,:]))

    intersect = left & right
    print(intersect)
    
    if len(intersect) == 0:
        res_array = np.append(left_path,right_path,axis = 0)
        res_set = left | right
        return res_array,res_set
    else:
        print('no self-avoidance!')
        return array, set #returns the pivoted path
    
#######################################################################################

#######################################################################################
#######################################################################################
 #At this point we are ready to tackle the given problems: 


########################################################################################


def determine_fractal(D,n,N): #Determines the fractal dimension with lenth 0-100 in D-Dimensions
    n_number = n.size
    logR = np.zeros(n_number)
    logn = np.zeros(n_number)
    logR_err = np.zeros(n_number)
    for i in range(n_number):

        logR[i], logR_err[i] = avg_char_size(D,n[i], N)
        logR[i], logR_err[i] = np.log(logR[i]),logR_err[i]/logR[i]
        logn[i] = np.log(n[i])

    #Fit a straight curve
    pval, pcov = curve_fit(linear, xdata=logn, ydata=logR, sigma=logR_err,p0=[1,-10])
    print(pval,pcov)
    x = np.linspace(logn[0],logn[-1],1000)
    y = pval[0]*x+pval[1]


    title = f'fractal dimension of {D}-dimensional walk'

    #plot results
    fig,ax = plt.subplots()
    ax.set_title(title)
    ax.grid()
    ax.set_xlabel('log(n)')
    ax.set_ylabel('2log(R)')

    ax.errorbar(logn,logR,logR_err,linestyle='none',label='data',marker = 'x')
    ax.plot(x,y,label='linear regression')
    ax.legend()
    print(logn)
    print(logR, logR_err)
    plt.show()


    d = pval[0]
    d_err = np.sqrt(pcov[1,1])
    d_ax = [1]
    d_ax_err = np.sqrt(pcov[0,0])

    #return results: d is the fractal dimension, d_ax is not relevant here
    return 2/d, 2*d_err/d**2, d_ax, d_ax_err

########################################################################################

def bias_comparison(D, n, N): #Determine values of R for different n using simple and biased sampling
    n_number = n.size
    R = np.zeros(n_number)
    R_err = np.zeros(n_number)
    R_biased = np.zeros(n_number)
    R_biased_err = np.zeros(n_number)

    for i in range(n_number):
        R[i], R_err[i], R_biased[i], R_biased_err[i] = avg_char_size_biased(D,n[i],N)
    
    fig,ax = plt.subplots()
    title = f'Determining R in {D} dimensions: weighted and unweighted'

    #plotting...

    ax.set_title(title)
    ax.grid()
    ax.set_xlabel('n')
    ax.set_ylabel('R')

    ax.errorbar(n,R,R_err,marker='x',label='unweighted',linestyle = 'none')
    ax.errorbar(n,R_biased,R_biased_err,marker='x',label='weighted', linestyle = 'none')
    ax.legend()
    plt.show()

    return R,R_err,R_biased,R_biased_err

##################################################################################

def sample_reptation(n,D,N,times): #Sampling using reptation
    
    array, set = None, None
    path_found = False

    attempts = 0

    while attempts < N: #first we try within "attempts"-attempts to generate a SAW with the required dimensions
                        #N is the maximal number of attempts before termination 

        try_array, try_set = generate_sarw(D,n,want_set=True) 
        l,D = try_array.shape

        attempts += 1
        if l >= n:
            attempts = N
            array, set = try_array, try_set

    if path_found == None:    #Terminate if no SAW is found, very unlikely with appropriate n
        print('no path found')
        return
    
    res = np.zeros(times)
    
    for i in range(times):     #The algorithm is applied repeatedly, R is calculated for the resulting sample
            start = array[0,:]
            end = array[-1,:]
            distance = start-end
            R_2 = np.sum(distance*distance)
            res[i] = R_2
            array,set = reptations(array,set,1)
    
    mu = np.sum(res)/times                         #in the end we average R
    sigma = np.sqrt(np.sum((res-mu)**2)/(times-1)/times)

    return mu, sigma

#######################################################################################

def reptation_comparison(D,n,N,times): #The following 4 functions perform the exact same operation but for the Kink-jump and pivot algorithms
    n_number = n.size
    R = np.zeros(n_number)
    R_err = np.zeros(n_number)


    for i in range(n_number):
        R[i], R_err[i] = sample_reptation(n[i],D,N,times)
    
    fig,ax = plt.subplots()
    title = f'Determining R in {D} dimensions: Sampling via Reptation'

    ax.set_title(title)
    ax.grid()
    ax.set_xlabel('n')
    ax.set_ylabel('R')

    ax.errorbar(n,R,R_err,marker='x',label='data',linestyle = 'none')
    ax.legend()
    plt.show()

    return R, R_err
    
######################################################################################

def sample_kinks(n,D,N,times):
    
    array, set = None, None
    path_found = False

    attempts = 0

    while attempts < N:

        try_array, try_set = generate_sarw(D,n,want_set=True) 
        l,D = try_array.shape

        attempts += 1
        if l >= n:
            attempts = N
            array, set = try_array, try_set

    if path_found == None:
        print('no path found')
        return
    
    res = np.zeros(times)
    
    for i in range(times):
            start = array[0,:]
            end = array[-1,:]
            distance = start-end
            R_2 = np.sum(distance*distance)
            res[i] = R_2
            array,set = Kinkjump(array,set,1)
            quick2Dplot(array)

    mu = np.sum(res)/times
    sigma = np.sqrt(np.sum((res-mu)**2)/(times-1)/times)

    return mu, sigma

#######################################################################################
#print(sample_kinks(50,2,100,100))
#######################################################################################

def kink_comparison(D,n,N,times):
    n_number = n.size
    R = np.zeros(n_number)
    R_err = np.zeros(n_number)


    for i in range(n_number):
        R[i], R_err[i] = sample_kinks(n[i],D,N,times)
    
    fig,ax = plt.subplots()
    title = f'Determining R in {D} dimensions: Sampling via the Kink-jump-algorithm'

    ax.set_title(title)
    ax.grid()
    ax.set_xlabel('n')
    ax.set_ylabel('R')

    ax.errorbar(n,R,R_err,marker='x',label='data',linestyle = 'none')
    ax.legend()
    plt.show()

    return R, R_err

#######################################################################################

def sample_pivots(n,D,N,times):
    
    array, set = None, None
    path_found = False

    attempts = 0

    while attempts < N:

        try_array, try_set = generate_sarw(D,n,want_set=True) 
        l,D = try_array.shape

        attempts += 1
        if l >= n:
            attempts = N
            array, set = try_array, try_set

    if path_found == None:
        print('no path found')
        return
    
    res = np.zeros(times)
    
    for i in range(times):
            start = array[0,:]
            end = array[-1,:]
            distance = start-end
            R_2 = np.sum(distance*distance)
            res[i] = R_2
            array,set = pivot(array,set)
            print(array)
    
    mu = int(np.sum(res))/times
    sigma = np.sqrt(np.sum((res-mu)**2)/(times-1)/times)

    return mu, sigma

#######################################################################################

def pivot_comparison(D,n,N,times):
    n_number = n.size
    R = np.zeros(n_number)
    R_err = np.zeros(n_number)


    for i in range(n_number):
        R[i], R_err[i] = sample_pivots(n[i],D,N,times)
    
    fig,ax = plt.subplots()
    title = f'Determining R in {D} dimensions: Sampling via the Pivot-algorithm'

    ax.set_title(title)
    ax.grid()
    ax.set_xlabel('n')
    ax.set_ylabel('R')

    ax.errorbar(n,R,R_err,marker='x',label='data',linestyle = 'none')
    ax.legend()
    plt.show()

    return R, R_err

#######################################################################################
#The previosly defined functions are now executed for solving the seperate problems.

######################################################################################

n3 = np.array([10,50,100])
n4 = np.array([10,20,50,100])
n6 = 2**np.array([1,2,3,4,6,7])+1
n5 = np.array([1,2,3,4,5])*20
N = 100

#####################################################################################

#d2, d_err2, d_ax2, d_ax_err2 = determine_fractal(2,n4,N) 
#d3, d_err3, d_ax3, d_ax_err3 = determine_fractal(3,n5,N)
#d4, d_err4, d_ax4, d_ax_err4 = determine_fractal(4,n5,N)
#d5, d_err5, d_ax4, d_ax_err5 = determine_fractal(5,n5,N)
#print(d2, d_err2, d3, d_err3, d4, d_err4, d5, d_err5)
#print(d2, d_err2)

#R,R_err,R_biased,R_biased_err = bias_comparison(2,n3,N)
#R_rep,R_err_rep = reptation_comparison(2,n5,N,times=100)
#R_piv,R_err_piv = pivot_comparison(2,n5,N,times=100)

#print(R,R_err,R_biased,R_biased_err)
#print(R_rep, R_err_rep)
#print(R_piv, R_err_piv)




