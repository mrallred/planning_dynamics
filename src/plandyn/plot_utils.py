"""Plotting helpers for the maze environment.

`plot_flat_frame` is ported from pysta (https://github.com/KrisJensen/pysta, commit 00e72f1;
MIT License, see NOTICE.md). The SVG mouse/cheese markers are replaced by plain matplotlib
markers ("o" for the agent, "*" for the goal) so no extra files or SVG packages are needed.
"""
import matplotlib.pyplot as plt
import numpy as np
import torch

from .maze_utils import index_to_loc, action_deltas

def plot_flat_frame(walls, figsize = (1.5,1.5), filename = None, cheese_size = 250, mouse_size = 150, lw = 4.5, goal = None, loc = None, optimal_actions = None, ax = None, vmap = None, goal_step_num = 0, cmap = "coolwarm", vmin = None, vmax = None, xlabel = None, show = False, **kwargs):
    """
    Function for plotting a snapshot of an environment
    
    Parameters
    ----------
    filename : str
        name of file to save to
    goal : int or tensor
        index of goal location. optionally full trajectory (don't plot if None)
    loc : int
        index of current location (don't plot if None)
    optimal_actions : list
        set of optimal actions as one-hot vectors
    ax : plt.axis
        if provided, plot on this ax instead of creating a new one
    vmap : tensor
        values to plot as a heatmap
    cmap : str
        plt colormap to use
    """
    
    if ax is None:
        plt.figure(figsize = figsize)
        ax = plt.gca()
    
    N = walls.shape[0]
    L = int(np.sqrt(N))

    ax.imshow(np.zeros((L, L)), cmap = "coolwarm", vmin = -1, vmax = 1, zorder = -100) # plot base environment
    # plot base grid of the world
    for i in range(L+1):
        ax.axvline(i-0.5, color = "k", zorder = 1)
        ax.axhline(i-0.5, color = "k", zorder = 1)

    for s in range(N): #for each state
        for i in range(walls.shape[-1]): #for each neighbor
            if bool(walls[s, i]):
                state = index_to_loc(s, L)
                if i == 0: #wall to the right
                    z1, z2 = state + np.array([0.5, 0.5]), state + np.array([0.5, -0.5])
                elif i == 1: #wall to the left
                    z1, z2 = state + np.array([-0.5, 0.5]), state + np.array([-0.5, -0.5])
                elif i == 2: #wall above
                    z1, z2 = state + np.array([0.5, 0.5]), state + np.array([-0.5, 0.5])
                elif i == 3: #wall below
                    z1, z2 = state + np.array([0.5, -0.5]), state + np.array([-0.5, -0.5])

                ax.plot([z1[0], z2[0]], [z1[1], z2[1]], color="k", ls="-", lw=lw)

    if vmap is not None: # optionally overlay a value map
        if vmin is None:
            vmin = vmap.min()
        if vmax is None:
            vmax = vmap.max()
        ax.imshow(vmap.reshape(L, L).T, cmap = cmap, vmin = vmin, vmax = vmax, zorder = -50)
    
    # plot goal location/trajectory
    if goal == None:
        None # don't plot goal
    elif type(goal) == int:
        goal_loc = index_to_loc(goal, L)
        ax.scatter(goal_loc[0]-0.04, goal_loc[1], color = "k", marker = "*", s = cheese_size, zorder = 80, lw = 0.75)
    else:
        goal_loc = index_to_loc(goal, L)[:, goal_step_num:]
        for i_g, g in enumerate(goal_loc.T[:-1]):
            g1 = goal_loc[:, i_g+1]
            col, alpha = np.ones(3)*0.5, 1.0
            col = np.array([222, 155, 0])/255
            col = np.ones(3)*0.5
            arrow = (i_g == goal_loc.shape[-1]-2)
            ax.arrow(g[0], g[1], g1[0]-g[0], g1[1]-g[1], color = col, alpha = alpha, length_includes_head = True, width = 0.1, head_width = 0.35*arrow, head_length = 0.45*arrow)
        ax.scatter(goal_loc[0, 0]-0.04, goal_loc[1, 0], color = "k", marker = "*", s = cheese_size, zorder = 99, lw = 0.75)
    
    if loc is not None: # plot current location
        agent_loc = index_to_loc(loc, L)
        ax.scatter(agent_loc[0], agent_loc[1], color = "k", marker = "o", s = mouse_size, lw = 1.25, zorder = 100)

    
    if optimal_actions is not None:
        opt_col = np.array([222, 155, 0])/255
        opt_col = np.array([245, 4, 0])/255
        optimal_action_inds = torch.where(optimal_actions)[0] # turn 1hot into indices
        if len(optimal_actions) == N: # allocentric actions
            for action in optimal_action_inds:
                loc = index_to_loc(action, L)
                ax.scatter(loc[0], loc[1], color = opt_col, marker = ".", s = 90, lw = 2.5, zorder = 90)
        else: # egocentric
            for action in optimal_action_inds:
                dloc = np.array(action_deltas[action])
                base = agent_loc + dloc*0.4
                ax.arrow(base[0], base[1], dloc[0]*0.7, dloc[1]*0.7, color = opt_col, width = 0.1, head_width = 0.35, head_length = 0.3, length_includes_head = True, zorder = 50)

    # parameters and save/show
    ax.set_xlabel(xlabel)
    ax.set_xlim(-0.5, L-0.5)
    ax.set_ylim(-0.5, L-0.5)
    ax.set_xticks([])
    ax.set_yticks([])

    if filename is not None:
        plt.savefig(filename, bbox_inches = "tight", transparent = True)
        
    if show:
        plt.show()
    
    if (filename is not None) or show:
        plt.close()
    
    return ax
