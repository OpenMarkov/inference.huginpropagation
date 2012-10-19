/*
 * Copyright 2011 CISIAD, UNED, Spain Licensed under the European Union Public
 * Licence, version 1.1 (EUPL) Unless required by applicable law, this code is
 * distributed on an "AS IS" basis, WITHOUT WARRANTIES OF ANY KIND.
 */

package org.openmarkov.inference.huginPropagation;

import java.util.ArrayList;

import org.openmarkov.core.exception.NotEnoughMemoryException;
import org.openmarkov.core.model.network.Variable;
import org.openmarkov.core.model.network.VariableType;
import org.openmarkov.core.model.network.potential.Potential;
import org.openmarkov.core.model.network.potential.operation.DiscretePotentialOperations;

/**
 * Contains a set of variables. The main difference with
 * openmarkov.inference.ClusterOfVariables is in method
 * openmarkov.inference.ClusterOfVariables#distributeEvidence
 * @author marias
 * @author fjdiez
 * @see openmarkov.inference.ClusterOfVariables
 */
public class HuginClique extends ClusterOfVariables
{
    // Attributes
    protected static String clusterNamePrefix = "Clique.";
    protected int           cliqueSize        = 0;

    // Constructor
    /**
     * @param huginForest <code>HuginForest</code>
     * @param cliqueVariables <code>ArrayList</code> of <code>Variable</code>
     * @param separatorVariables <code>ArrayList</code> of <code>Variable</code>
     */
    public HuginClique (HuginForest huginForest,
                        ArrayList<Variable> cliqueVariables,
                        ArrayList<Variable> separatorVariables)
    {
        super (huginForest, cliqueVariables);
        name = clusterNamePrefix + (huginForest.getNumNodes () - 1);
        this.separatorVariables = separatorVariables;
    }

    // Methods
    /**
     * First part of Hugin algorithm. Can store or not messages to calculate
     * faster.
     * @param storageLevel (0: no storage, 1: stores the upgoing messages, 2:
     *            stores also downgoing messages)
     * @throws NotEnoughMemoryException
     */
    public Potential collectEvidence (int storageLevel)
        throws NotEnoughMemoryException
    {
        return super.collectEvidence (storageLevel);
    }

    @SuppressWarnings("unchecked")
    /** @param storageLevel <code>int</code>
     * @throws <code>PotentialOperationException</code> */
    public void distributeEvidence (int storageLevel)
        throws NotEnoughMemoryException
    {
        ArrayList<HuginClique> children = (ArrayList<HuginClique>) ((Object) getChildren ());
        for (HuginClique childClique : children)
        {
            Potential upgoingChildMessage = childClique.getUpgoingMessage (storageLevel);
            Potential posteriorMarginalized = DiscretePotentialOperations.marginalize (posteriorPotential,
                                                                                       childClique.getSeparatorVariables ());
            Potential division = DiscretePotentialOperations.divide (posteriorMarginalized,
                                                                     upgoingChildMessage);
            ArrayList<Potential> auxPotentials = new ArrayList<Potential> ();
            auxPotentials.add (division);
            Potential oldChildPosteriorPotential = childClique.getPosteriorPotential (storageLevel);
            auxPotentials.add (oldChildPosteriorPotential);
            childClique.setPosteriorPotential (DiscretePotentialOperations.multiply (auxPotentials));
            childClique.distributeEvidence (storageLevel);
        }
    }

    /**
     * @param variablesList <code>ArrayList</code> of <code>Variable</code>
     * @return <code>true</code> if all the variables in
     *         <code>variablesList</code> are included in the clique variables
     */
    public boolean containsAll (ArrayList<Variable> variablesList)
    {
        if (clusterVariables.containsAll (variablesList))
        {
            return true;
        }
        return false;
    }

    /**
     * @return Clique size = productory of number of states of variable (all of
     *         them discrete) <code>int</code>
     */
    @SuppressWarnings("unchecked")
    public int size ()
    {
        if (cliqueSize == 0)
        {
            cliqueSize = 1;
            ArrayList<Variable> cliqueVariables = (ArrayList<Variable>) node.getObject ();
            for (Variable variable : cliqueVariables)
            {
                if (variable.getVariableType () == VariableType.FINITE_STATES)
                {
                    cliqueSize *= variable.getNumStates ();
                }
            }
        }
        return cliqueSize;
    }
}
