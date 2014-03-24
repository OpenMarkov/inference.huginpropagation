/*
 * Copyright 2011 CISIAD, UNED, Spain Licensed under the European Union Public
 * Licence, version 1.1 (EUPL) Unless required by applicable law, this code is
 * distributed on an "AS IS" basis, WITHOUT WARRANTIES OF ANY KIND.
 */

package org.openmarkov.inference.huginPropagation;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;

import org.openmarkov.core.model.graph.Graph;
import org.openmarkov.core.model.graph.Link;
import org.openmarkov.core.model.graph.Node;
import org.openmarkov.core.model.network.NodeType;
import org.openmarkov.core.model.network.Variable;
import org.openmarkov.core.model.network.VariableType;
import org.openmarkov.core.model.network.potential.Potential;

/**
 * Represent a tree of <code>ClustersOfVariable</code>.
 * @version 1.0
 * @author Manuel Arias
 * @author Francisco Javier Diez
 * @since OpenMarkov 1.0
 * @see ClusterOfVariables.networks.ClusterOfVariables
 * @see openmarkov.networks.ClusterTreeNode
 */
public abstract class ClusterForest
{
    // Attributes
    protected int                                   numClusters;
    protected ArrayList<ClusterOfVariables>         rootClusters;
    /**
     * this <code>HashMap</code> stores the smallest cluster containing each
     * variable.
     */
    protected HashMap<Variable, ClusterOfVariables> variables2Clusters;
    /** Associated graph */
    protected Graph                                 graph;
    
    /** Order of elimination of variables */
   // protected List<Variable> variableEliminationOrder = null;
    // Map with insertion-order
    protected LinkedHashMap <Variable, VariableType> variableEliminationOrder = null;
    
    // Constructors
    /** Empty constructor */
    public ClusterForest ()
    {
        rootClusters = new ArrayList<ClusterOfVariables> ();
        variables2Clusters = new HashMap<Variable, ClusterOfVariables> ();
        variableEliminationOrder = new LinkedHashMap<Variable, VariableType>(); // initialization variable elimination order map
        graph = new Graph ();
    }

    /** @param rootCluster <code>ClusterOfVariables</code> */
    public ClusterForest (ClusterOfVariables rootCluster)
    {
        this ();
        rootClusters.add (rootCluster);
    }

    // Methods
    /** @return <code>ArrayList</code> of <code>ClusterOfVariables</code> */
    @SuppressWarnings("unchecked")
    public List<ClusterOfVariables> getNodes ()
    {
        List<ClusterOfVariables> rootCliques = (ArrayList<ClusterOfVariables>) getRootClusters ().clone ();
        List<ClusterOfVariables> cliques = new ArrayList<ClusterOfVariables> ();
        while (rootCliques.size () != 0)
        {
            int lastCliqueIndex = rootCliques.size () - 1;
            HuginClique cliqueToExpand = (HuginClique) rootCliques.get (lastCliqueIndex);
            rootCliques.remove (lastCliqueIndex);
            List<ClusterOfVariables> children = cliqueToExpand.getChildren ();
            if (children.size () >= 0)
            {
                rootCliques.addAll (children);
            }
            cliques.add (cliqueToExpand);
        }
        return cliques;
    }

    /** @param cluster <code>ClusterOfVariables</code>. */
    public void addCluster (ClusterOfVariables cluster)
    {
        rootClusters.add (cluster);
    }

    /**
     * @param variable <code>Variable</code>.
     * @return One of the clusters containing the variable; more precisely, the
     *         cluster associated to that variable in the <code>hashMap</code>
     *         variables2Clusters.
     */
    public ClusterOfVariables getCluster (Variable variable)
    {
        return variables2Clusters.get (variable);
    }

    /**
     * @return The collection stored in this class: <code>ArrayList</code> of
     *         <code>ClusterOfVariables</code>
     */
    public ArrayList<ClusterOfVariables> getRootClusters ()
    {
        return rootClusters;
    }

    /**
     * @param variable <code>Variable</code>.
     * @param potential <code>Potential</code>.
     */
    public void introduceFindingPotential (Variable variable, Potential potential)
    {
    }

    public void increaseNumNodes ()
    {
        numClusters++;
    }

    /** @param cluster <code>ClusterOfVariables</code>. */
    public void setClusterAsRoot (ClusterOfVariables cluster)
    {
        rootClusters.add (cluster);
    }

    /** @param cluster <code>ClusterOfVariables</code>. */
    protected void removeClusterAsRoot (ClusterOfVariables cluster)
    {
        rootClusters.remove (cluster);
    }
    
    /** @return numClusters <code>int</code> */
    public int getNumNodes ()
    {
        return numClusters;
    }

    /** @return Associated graph <code>Graph</code> */
    public Graph getGraph ()
    {
        return graph;
    }

    /**
     * @return The collection stored in this class: <code>ArrayList</code> of
     *         <code>VariableEliminationOrder</code>
     */
    protected LinkedHashMap<Variable, VariableType> getVariableEliminationOrder () {
        return variableEliminationOrder;
    }
    
    protected void addVariableEliminationOrder (Variable variable, VariableType variableType){
    	variableEliminationOrder.put(variable,variableType);
    }

    protected void emptyVariableEliminationOrder () {
        variableEliminationOrder.clear();
    }
    
    /**
     * Generates a string with root clusters (more than one in construction
     * time) and non root clusters.
     * @return <code>String</code>
     */
    public String toString ()
    {
        StringBuffer out = new StringBuffer ();
        out.append ("Root cluster");
        if (rootClusters.size () > 1)
        {
            out.append ("s");
        }
        out.append(":");
        
        for (ClusterOfVariables cluster : rootClusters)
        {
            out.append ("\n  " + cluster.toString ());
        }
        out.append ("\nNodes (" + graph.getNodes ().size () + "):");
        for (Node clique : graph.getNodes ())
        {
            out.append("\n  " + clique.getObject ().toString ());
        }
        out.append("\nLinks (" + graph.getLinks ().size () +"):");
        for (Link link : graph.getLinks ())
        {
            out.append("\n  "+ ((ClusterOfVariables) link.getNode1 ().getObject ()).getName () + " -> "
                  + ((ClusterOfVariables) link.getNode2 ().getObject ()).getName ());
        }
        return out.toString ();
    }
}