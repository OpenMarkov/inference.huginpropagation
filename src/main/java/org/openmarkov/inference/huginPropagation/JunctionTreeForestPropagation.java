/*
 * Copyright 2011 CISIAD, UNED, Spain Licensed under the European Union Public
 * Licence, version 1.1 (EUPL) Unless required by applicable law, this code is
 * distributed on an "AS IS" basis, WITHOUT WARRANTIES OF ANY KIND.
 */

package org.openmarkov.inference.huginPropagation;

import org.openmarkov.core.exception.CanNotDoEditException;
import org.openmarkov.core.exception.ConstraintViolationException;
import org.openmarkov.core.exception.DoEditException;
import org.openmarkov.core.exception.IncompatibleEvidenceException;
import org.openmarkov.core.exception.NonProjectablePotentialException;
import org.openmarkov.core.exception.NotEvaluableNetworkException;
import org.openmarkov.core.exception.UnexpectedInferenceException;
import org.openmarkov.core.exception.WrongCriterionException;
import org.openmarkov.core.inference.annotation.InferenceAnnotation;
import org.openmarkov.core.inference.heuristic.EliminationHeuristic;
import org.openmarkov.core.model.network.Node;
import org.openmarkov.core.model.network.ProbNet;
import org.openmarkov.core.model.network.Variable;
import org.openmarkov.core.model.network.potential.Intervention;

import java.util.ArrayList;
import java.util.List;

/**
 * Create objects for Hugin algorithm inference. This class is nearly empty
 * because the algorithm is implemented in <code>JunctionTreeForest</code> construction
 * and in <code>openmarkov.inference.ClusterPropagation</code>.
 * @author artasom
 * @version 1.0
 */
@InferenceAnnotation(name = "StrongJunctionTree")
public class JunctionTreeForestPropagation extends ClusterPropagation
{
    // Constructor
    /**
     * @param probNet <code>ProbNet</code>
     * @throws NotEvaluableNetworkException
     */
    /*
         * @param heuristic <code>EliminationHeuristic</code>
     * @param pNESupport <code>PNESupport</code>
     * @throws ConstraintViolationException
     */
    public JunctionTreeForestPropagation (ProbNet probNet, String networkType)
        throws NotEvaluableNetworkException
    {
        super (probNet, networkType);
    }

    @Override
    public Intervention getOptimalStrategy() throws IncompatibleEvidenceException, UnexpectedInferenceException {
        return null;
    }

    // Methods
    @Override
    /** Creates a HuginForest for a Markov network having a root clique 
     *   containing all the<code>queryNodes</code>. 
     * @param markovNet <code>ProbNet</code> This Markov network will be 
     *   destroyed.
     * @param heuristic <code>EliminationHeuristic</code>
     * @param queryNodes <code>ArrayList</code> of <code>Node</code>
     * @param pNESupport <code>PNESupport</code> 
     * @return A <code>HuginForest</code> */
    protected ClusterForest createForest (ProbNet markovNet,
                                          EliminationHeuristic heuristic,
                                          List<Node> queryNodes,
                                          ArrayList<Variable> decisionVariables,
                                          String networkType)
        throws ConstraintViolationException,
        CanNotDoEditException,
        NonProjectablePotentialException,
        WrongCriterionException,
        DoEditException
    {
        return new JunctionTreeForest (markovNet, heuristic, queryNodes, decisionVariables);
    }

    @Override
    /** Creates a HuginForest from a MarkovNet having a rootClique containing
     * all the<code>queryNodes</code>. 
     * @return A <code>HuginForest</code> 
     * @param markovNet <code>ProbNet</code> This Markov network will be 
     *   destroyed.
     * @param heuristic <code>EliminationHeuristic</code> */
    protected ClusterForest createForest (ProbNet markovNet,
                                          EliminationHeuristic heuristic,
                                          ArrayList<Variable> decisionVariables,
                                          String networkType)
        throws DoEditException,
        NonProjectablePotentialException,
        WrongCriterionException
    {
        return new JunctionTreeForest (markovNet, heuristic,decisionVariables,networkType);
    }

    /**
     * Creates a HuginForest for a MarkovNet.
     * @return A <code>HuginForest</code>
     * @param markovNet <code>ProbNet</code> This Markov network will be
     *            destroyed.
     * @throws WrongCriterionException
     * @throws NonProjectablePotentialException
     * @throws DoEditException
     */
    protected ClusterForest createForest (ProbNet markovNet, ArrayList<Variable> decisionVariables, String networkType)
        throws DoEditException,
        NonProjectablePotentialException,
        WrongCriterionException
    {
        return new JunctionTreeForest (markovNet, heuristic, decisionVariables,networkType);
    }
}
