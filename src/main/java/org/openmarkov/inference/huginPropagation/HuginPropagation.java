/*
* Copyright 2011 CISIAD, UNED, Spain
*
* Licensed under the European Union Public Licence, version 1.1 (EUPL)
*
* Unless required by applicable law, this code is distributed
* on an "AS IS" basis, WITHOUT WARRANTIES OF ANY KIND.
*/

package org.openmarkov.inference.huginPropagation;

import java.util.ArrayList;
import java.util.HashMap;

import org.openmarkov.core.inference.InferenceAlgorithm;
import org.openmarkov.core.inference.annotation.InferenceAnnotation;
import org.openmarkov.core.action.PNESupport;
import org.openmarkov.core.exception.CanNotDoEditException;
import org.openmarkov.core.exception.ConstraintViolationException;
import org.openmarkov.core.exception.DoEditException;
import org.openmarkov.core.exception.IncompatibleEvidenceException;
import org.openmarkov.core.exception.NonProjectablePotentialException;
import org.openmarkov.core.exception.NormalizeNullVectorException;
import org.openmarkov.core.exception.NotEnoughMemoryException;
import org.openmarkov.core.exception.NotEvaluableNetworkException;
import org.openmarkov.core.exception.WrongCriterionException;
import org.openmarkov.core.inference.annotation.InferenceAnnotation;
import org.openmarkov.core.inference.heuristic.EliminationHeuristic;
import org.openmarkov.core.model.graph.Node;
import org.openmarkov.core.model.network.ProbNet;
import org.openmarkov.core.model.network.Variable;
import org.openmarkov.core.model.network.potential.TablePotential;

/** Create objects for Hugin algorithm inference. This class is nearly empty
 *  because the algorithm is implemented in <code>HuginForest</code> 
 *  construction and in <code>openmarkov.inference.ClusterPropagation</code>.
 * @author marias
 * @author fjdiez
 * @version 1.0
 * @since OpenMarkov 1.0
 * @see openmarkov.graphs.Graph
 * @see openmarkov.inference.heuristics.CanoMoralElimination
 * @see openmarkov.networks.EvidenceCase
 * @see openmarkov.networks.Finding */
@InferenceAnnotation(name="HuginPropagation")
public class HuginPropagation extends ClusterPropagation {

    // Constructor
    /** @param probNet <code>ProbNet</code>
	 * @param heuristic <code>EliminationHeuristic</code>
	 * @param pNESupport <code>PNESupport</code> 
     * @throws ConstraintViolationException 
     * @throws NotEvaluableNetworkException */
	public HuginPropagation(ProbNet probNet) throws ConstraintViolationException, 
    		NotEvaluableNetworkException {
    	super(probNet);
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
	protected ClusterForest createForest(ProbNet markovNet, 
			EliminationHeuristic heuristic,
			ArrayList<Node> queryNodes, PNESupport pNESupport) 
	throws NotEnoughMemoryException, ConstraintViolationException, 
	CanNotDoEditException, NonProjectablePotentialException, 
	WrongCriterionException, DoEditException {
		return new HuginForest(markovNet, heuristic, queryNodes, pNESupport);
	}
    
	@Override
    /** Creates a HuginForest from a MarkovNet having a rootClique containing
     * all the<code>queryNodes</code>. 
     * @return A <code>HuginForest</code> 
     * @param markovNet <code>ProbNet</code> This Markov network will be 
     *   destroyed.
     * @param heuristic <code>EliminationHeuristic</code> */
	protected ClusterForest createForest(ProbNet markovNet, 
			EliminationHeuristic heuristic, PNESupport pNESupport) 
	throws NotEnoughMemoryException, DoEditException, 
	NonProjectablePotentialException, WrongCriterionException {
		return new HuginForest(markovNet, heuristic, pNESupport);
	}

    /** Creates a HuginForest for a MarkovNet. 
     * @return A <code>HuginForest</code> 
     * @param markovNet <code>ProbNet</code> This Markov network will be 
     *   destroyed. 
     * @throws WrongCriterionException 
     * @throws NonProjectablePotentialException 
     * @throws DoEditException 
     * @throws NotEnoughMemoryException */
    protected ClusterForest createForest(ProbNet markovNet,  
    		PNESupport pNESupport) 
    throws NotEnoughMemoryException, DoEditException, 
    NonProjectablePotentialException, WrongCriterionException {
    	return new HuginForest(markovNet, heuristic, pNESupport);
    }

	
	
}
