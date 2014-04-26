/*
 * Copyright 2011 CISIAD, UNED, Spain Licensed under the European Union Public
 * Licence, version 1.1 (EUPL) Unless required by applicable law, this code is
 * distributed on an "AS IS" basis, WITHOUT WARRANTIES OF ANY KIND.
 */

package org.openmarkov.inference.huginPropagation;

import org.openmarkov.core.action.PNESupport;
import org.openmarkov.core.exception.*;
import org.openmarkov.core.inference.InferenceAlgorithm;
import org.openmarkov.core.inference.PartialOrder;
import org.openmarkov.core.inference.heuristic.EliminationHeuristic;
import org.openmarkov.core.inference.heuristic.HeuristicFactory;
import org.openmarkov.core.model.network.*;
import org.openmarkov.core.model.network.potential.EvidencePotentials;
import org.openmarkov.core.model.network.potential.Potential;
import org.openmarkov.core.model.network.potential.PotentialRole;
import org.openmarkov.core.model.network.potential.TablePotential;
import org.openmarkov.core.model.network.potential.operation.DiscretePotentialOperations;
import org.openmarkov.core.model.network.type.BayesianNetworkType;
import org.openmarkov.core.model.network.type.InfluenceDiagramType;
import org.openmarkov.inference.heuristic.minimalFillIn.MinimalFillIn;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
//import org.openmarkov.inference.heuristic.inversePartialOrderElimination.InversePartialOrderElimination;
/**
 * This abstract class defines the basic operations to create a
 * <code>ClusterForest</code> given a <code>ProbNet</code> and to obtain the
 * individual and join probabilities of a set of variables.
 * @author marias
 * @author fjdiez
 * @version 1.0
 * @since OpenMarkov 1.0
 */
public abstract class ClusterPropagation extends InferenceAlgorithm
{
    /**
     * Indicates the amount of intermediate results stored by the propagation
     * algorithm
     */
    public enum StorageLevel {
        NO_STORAGE, // No storage
        MEDIUM, // Medium storage = up going messages
        FULL // Maximum storage = up going messages and posterior potentials.
    }

    // Attributes
    protected ClusterForest        clusterForest;
    /** Indicates next node to eliminate when compiling the net. */
    protected EliminationHeuristic heuristic;
    protected boolean              netCompiled;
    protected boolean              isEvidencePropagated;
    protected EvidenceCase         evidence = new EvidenceCase ();

    /**
     * Indicates the amount of intermediate results stored by the propagation
     * algorithm 
     */
    protected StorageLevel storageLevel = StorageLevel.MEDIUM;

    // Constructor
    /**
     * @param probNet <code>ProbNet</code>.
     * @throws ConstraintViolationException
     * @throws NotEvaluableNetworkException
     */
    public ClusterPropagation (ProbNet probNet)
        throws NotEvaluableNetworkException
    {
        super (probNet);
        this.probNet = probNet.copy ();

        PNESupport pNESupport = probNet.getPNESupport ();
        if (pNESupport == null)
        {
            pNESupport = new PNESupport (false);
        }

        this.pNESupport = pNESupport;
        netCompiled = false;
        isEvidencePropagated = false;

        setConditioningVariables(new ArrayList<Variable>());
        setHeuristicFactory(new HeuristicFactory() {
            @Override
            public EliminationHeuristic getHeuristic(ProbNet probNet, List<List<Variable>> variables) {
                return new MinimalFillIn(probNet, variables);
                // TODO: remove. Just testing purposes
                //return new InversePartialOrderElimination(probNet, variables);
            }
        });
    }

    // Methods
    /**
     * Creates a ClusterForest given a MarkovNetwork and a query (a set of
     * variables of interest).
     * @param markovNet <code>ProbNet</code>.
     * @param heuristic <code>EliminationHeuristic</code>.
     * @throws WrongCriterionException
     * @throws NonProjectablePotentialException
     * @throws CanNotDoEditException
     * @throws ConstraintViolationException
     * @throws DoEditException
     */
    protected abstract ClusterForest createForest (ProbNet markovNet,
                                                   EliminationHeuristic heuristic,
                                                   List<Node> queryNodes,
                                                   ArrayList<Variable> decisionVariables)
        throws ConstraintViolationException,
        CanNotDoEditException,
        NonProjectablePotentialException,
        WrongCriterionException,
        DoEditException;

    /**
     * Creates a <code>ClusterForest</code> given a <code>MarkovNet</code>.
     * @param markovNet <code>ProbNet</code>.
     * @param heuristic <code>EliminationHeuristic</code>.
     * @throws WrongCriterionException
     * @throws NonProjectablePotentialException
     * @throws DoEditException
     */
    protected abstract ClusterForest createForest (ProbNet markovNet,
                                                   EliminationHeuristic heuristic,
                                                   ArrayList<Variable> decisionVariables)
        throws DoEditException,
        NonProjectablePotentialException,
        WrongCriterionException;
    
    @Override
    public boolean isEvaluable (ProbNet probNet)
    {
        return (probNet.getNetworkType ().equals (BayesianNetworkType.getUniqueInstance ()) ||
        		probNet.getNetworkType ().equals (InfluenceDiagramType.getUniqueInstance ()));
    }

    @Override
    public TablePotential getGlobalUtility ()
        throws IncompatibleEvidenceException
    {
        // TODO Auto-generated method stub
        return null;
    }

    @Override
    public HashMap<Variable, TablePotential> getProbsAndUtilities ()
        throws IncompatibleEvidenceException
    {
        return getProbsAndUtilities (probNet.getVariables ());
    }

    
    /**
     * Creates a <code>ClusterForest</code>, introduce the evidence and for each
     * root cluster collects the evidence and distribute the evidence.
     * @see org.openmarkov.inference.huginPropagation.ClusterOfVariables #collectEvidence(int)
     * @see org.openmarkov.inference.huginPropagation.ClusterOfVariables #distributeEvidence(int)
     * @param variablesOfInterest
     * @return A <code>HashMap</code> with a potential for each variable
     *         identified by the variable name
     */
    // * @param evidence
    @Override
    public HashMap<Variable, TablePotential> getProbsAndUtilities (List<Variable> variablesOfInterest)
        throws IncompatibleEvidenceException
    {
        // to be returned
        HashMap<Variable, TablePotential> individualProbabilities = new HashMap<> ();
        
        
        
        // TODO: strategy. Here or in propagateProbabilities()????
        // Strategy ???? 
        /*
         * de crremovedecionnodeve edit
         * 
	@Override
	protected TablePotential marginalizePotentials(List<TablePotential> potentials) {

		TablePotential[] newPotentials = DiscretePotentialOperations.multiplyAndMaximizeUniformly(
				potentials, variable);
		TablePotential newPotential = newPotentials[0];
		if (DiscretePotentialOperations.isThereAUtilityPotential(potentials)) {
			// Save the policy
			policy = newPotentials[1];
		}
		return newPotential;
	}
        */

        
        // DUDA: ORDEN DE ELIMINACIÓN NECESARIO???
        
        // EL ORDEN HAY QUE IMPLEMENTARLO EN ???
        
        // *******  
        // propagateProbabilities()
        // *********
        
        
        // Sí, el orden de eliminación es importante... Es
        // necesario seguir el que se ha establcido en la creación del bosque
        
        // Básicamente parece lo mismo (quizá salvo el orden) y comprobar si marginalizar o maximizar... ¿Se lo tragará el sistema?
        // porque claro... No es "individualProbabilities.put" o sí...Mmmm.
        
        
        
        
        
        // Compile prior potentials... What happens when this faces utility nodes... ???
        // we cannot yet "maximize", can we?
        // TODO: check if neccesary to send to compilePriorPotentials clusterForestVariableEliminationOrder. Now, it is NOT done!
        if (!netCompiled)
        {
            compilePriorPotentials ();
        }
        // TODO: check if necessary to send to compilePriorPotentials clusterForestVariableEliminationOrder. Now, it is done, in the call in propagateProbabilities ()
        if(!isEvidencePropagated)
        {
            // propagates evidence
            propagateProbabilities ();
        }

        /*
       LinkedHashMap<Variable, Integer> clusterForestVariableEliminationOrder = clusterForest.getVariableEliminationOrder();

        // TODO: check this possibility...
        // If there is no elimination order, we are not dealing with and 
        // strong junction tree
        if (clusterForestVariableEliminationOrder != null) {
        	if (clusterForestVariableEliminationOrder.size() > 0) {
        		
        	}
        }
        */
        
        // gets the posterior probability of each variable
        List<Variable> variablesNoEvidence = new ArrayList<Variable> (variablesOfInterest);

        // artasom
        List<Variable> variablesOfInterestNoDecisionNoUtility = new ArrayList<Variable> (variablesOfInterest);
        variablesOfInterestNoDecisionNoUtility.removeAll(probNet.getVariables(NodeType.DECISION));
        variablesOfInterestNoDecisionNoUtility.removeAll(probNet.getVariables(NodeType.UTILITY));
        variablesNoEvidence.removeAll(probNet.getVariables(NodeType.DECISION));
        variablesNoEvidence.removeAll(probNet.getVariables(NodeType.UTILITY));
        // artasom

        variablesNoEvidence.removeAll (evidence.getVariables ());
        //for (Variable variable : variablesOfInterest)
        for (Variable variable : variablesOfInterestNoDecisionNoUtility)
        {
            ClusterOfVariables cluster = clusterForest.getCluster (variable);
            List<Variable> variablesToKeep = new ArrayList<Variable> (1);
            variablesToKeep.add (variable);
            
            
            



            // TODO: this is necessary for SJT???
 /*
            individualProbabilities.put (variable,
                                         (TablePotential) DiscretePotentialOperations.marginalize (cluster.getPosteriorPotential (storageLevel),
                                                                                                   variablesToKeep));*/
            individualProbabilities.put (variable,
                    DiscretePotentialOperations.marginalize (cluster.getPosteriorPotential (storageLevel).get(0),
                            variablesToKeep));

        }
        // Normalize potentials in individualProbabilities
        for (Variable variable : variablesNoEvidence)
        {
            try
            {
            	individualProbabilities.put (variable, DiscretePotentialOperations.normalize (individualProbabilities.get (variable)));
            }
            catch (NormalizeNullVectorException e)
            {
                throw new IncompatibleEvidenceException ("Incompatible evidence");
            }
        }
        return EvidencePotentials.addEvidencePotentials (individualProbabilities,
                                                         variablesOfInterest, evidence);
    }
    
    
    @Override
    public void setPostResolutionEvidence (EvidenceCase postResolutionEvidence)
    {
        super.setPostResolutionEvidence (postResolutionEvidence);
        try
        {
            updateEvidence();
        }
        catch (IncompatibleEvidenceException e)
        {
            e.printStackTrace();
        }
        
    }

    @Override
    public void setPreResolutionEvidence (EvidenceCase preResolutionEvidence)
    {
        super.setPreResolutionEvidence (preResolutionEvidence);
        try {
            updateEvidence();
        }
        catch (IncompatibleEvidenceException e) {
            e.printStackTrace();
        }
    }
    
    /**
    /**
     * Creates the <code>clusterForest</code>, introduces evidence and calls
     * <code>collectEvidence</code> in all the root clusters
     * @param variables <code>ArrayList</code> of <code>Variable</code>
     * @return One marginalized potential with the
     *         <code>variablesOfInterest</code> join probability table.
     *         <code>Potential</code>
     */
    //  * @param evidenceCase <code>EvidenceCase</code>
    @Override
    public TablePotential getJointProbability (List<Variable> variables)
    {
        if (!netCompiled)
        {
            compilePriorPotentials ();
        }
        if(!isEvidencePropagated)
        {
            propagateProbabilities ();
        }
        ClusterOfVariables queryCluster = getQueryCluster (clusterForest, variables);

        TablePotential jointProbability = null;
        /*
        ESTA MAL!!!
        TablePotential jointProbability = (TablePotential)DiscretePotentialOperations.marginalize (queryCluster.getPosteriorPotential (storageLevel), variables);
         */

        // TODO Investigate why at this point the potential's role is CONDITIONAL PROBABILITY
        jointProbability.setPotentialRole (PotentialRole.JOINT_PROBABILITY);
        try
        {
            jointProbability = DiscretePotentialOperations.normalize (jointProbability);
        }
        catch (NormalizeNullVectorException e)
        {
            e.printStackTrace();
        }
        return jointProbability;
    }

    /** Looks for the cluster that contains all the <code>queryVariables</code>
     * @param clusterForest <code>ClusterForest</code>
     * @param queryVariables <code>ArrayList</code> of <code>Variable</code>
     * @return A <code>ClusterOfVariables</code> */
    protected ClusterOfVariables getQueryCluster (ClusterForest clusterForest,
                                                 List<Variable> queryVariables)
    {
        // Brute force algorithm
        int numQueryVariables = queryVariables.size ();
        for (ClusterOfVariables cluster : clusterForest.getNodes ())
        {
            List<Variable> clusterVariables = cluster.getVariables ();
            if ((clusterVariables.size () >= numQueryVariables)
                && (clusterVariables.containsAll (queryVariables)))
            {
                return cluster;
            }
        }
        return null;
    }

    private void updateEvidence() throws IncompatibleEvidenceException
    {
        evidence = joinPreAndPostResolutionEvidence ();
        
        if (!netCompiled) {
            compilePriorPotentials ();
        }        
        introduceEvidence (evidence);
        isEvidencePropagated = false;        
    }
    
    private void propagateProbabilities ()
    {
        for (ClusterOfVariables cluster : clusterForest.getRootClusters ())
        {
            // collects the evidence and assigns the resulting potential
            // as the posterior potential of this root cluster
            // am TablePotential collectedEvidence = cluster.collectEvidence (storageLevel);
            // TODO: send elimination order??? I am keen to think yes
            List<TablePotential> collectedEvidence = cluster.collectEvidence (storageLevel);
            cluster.setPosteriorPotential (collectedEvidence);
            cluster.distributeEvidence (storageLevel);
        }
        isEvidencePropagated = true;        
    }

    private EvidenceCase joinPreAndPostResolutionEvidence ()
        throws IncompatibleEvidenceException
    {
        EvidenceCase evidence = new EvidenceCase (getPreResolutionEvidence ());
        try
        {
            evidence.addFindings (getPostResolutionEvidence ().getFindings ());
        }
        catch (InvalidStateException e)
        {
            // TODO Auto-generated catch block
            e.printStackTrace ();
        }
        return evidence;
    }

    /**
     * For each <code>Finding</code> in the <code>EvidenceCase</code> gets the
     * <code>Potential</code> associated to the probability and insert this in
     * the <code>ClusterOfVariables</code> associated to the finding variable
     * @param evidenceCase <code>EvidenceCase</code>.
     * @throws InvalidStateException
     */
    private void introduceEvidence (EvidenceCase evidenceCase)
    {
        // gets the evidence in an ArrayList<Potential>
        List<Finding> findings = null;
        if (evidenceCase != null) {
            findings = evidenceCase.getFindings ();
        }
        if ((findings != null) && (findings.size () > 0)) {
            ArrayList<TablePotential> evidencePotentials = new ArrayList<TablePotential> ();
            for (Finding finding : findings)
            {
                // Role = JOIN_PROBABILITY only for Bayesian Networks
                try
                {
                    evidencePotentials.add (finding.getVariable ().deltaTablePotential (finding.getState ()));
                }
                catch (InvalidStateException e)
                {
                    // Can not happen
                }
            }
            // inserts the evidence
            for (TablePotential potential : evidencePotentials)
            {
                // each potential has only one variable in the 0 position
                Variable variable = potential.getVariables ().get (0);
                // selects a cluster containing the variable
                ClusterOfVariables cluster = clusterForest.getCluster (variable);
                cluster.addEvidencePotential (potential);
            }
        }
    }

    /** @return storageLevel <code>StorageLevel</code>. */
    public StorageLevel getStorageLevel ()
    {
        return storageLevel;
    }

    /** @param storageLevel <code>StorageLevel</code>. */
    public void setStorageLevel (StorageLevel storageLevel)
    {
        this.storageLevel = storageLevel;
    }

    /**
     * Creates a <code>ClusterForest</code> given the potentials stored in the
     * <code>probNet</code>
     */
    public void compilePriorPotentials ()
    {
        try
        {
        	// If they are decisions, the informational links must be drawn
        	if (probNet.getNetworkType ().equals (InfluenceDiagramType.getUniqueInstance ())) {
        		drawInformationalLinks(probNet);
        	}
        	
            ProbNet markovNet = UtilMarkovNet.buildMarkovNet (probNet.getPotentials ());
            
            if (probNet.getNetworkType ().equals (InfluenceDiagramType.getUniqueInstance ())) {
            	PartialOrder partialOrder = new PartialOrder(probNet);
                // Build list of variables to eliminate
                List<Variable> variablesToEliminate = probNet.getChanceAndDecisionVariables();
                // Evidence variables are removed from the list
                variablesToEliminate.removeAll(evidence.getVariables());
                // And also conditioning variables are removed
                variablesToEliminate.removeAll(getConditioningVariables());
                // An heuristic is obtained taking in count different variables
            	heuristic = factoryHeuristic(markovNet, new ArrayList<Variable>(),new ArrayList<Variable>(),new ArrayList<Variable>(),variablesToEliminate,partialOrder);
            }
            else {
            	heuristic = heuristicFactory (markovNet);
            }
            
		    // With both the markov network and the heuristic, a cluster forest is created
            clusterForest = createForest (markovNet, heuristic, (ArrayList<Variable>) probNet.getVariables(NodeType.DECISION));


            // TODO: send elimination order???
            // TODO: include in the compilation of prior potentials a sum of the utility potentials...
            // Multiply prior potentials in each clique to form one prior potential
            for (ClusterOfVariables rootCluster : clusterForest.getRootClusters ()) {
                rootCluster.compilePriorPotentials ();
            }
            netCompiled = true;
        }
        catch (DoEditException | NonProjectablePotentialException | WrongCriterionException | WrongGraphStructureException e)
        {
            e.printStackTrace ();
        }       
    }

    /**
     * Creates an heuristic associated to <code>network</code>
     * @param markovNetwork <code>MarkovDecisionNetwork</code>
     * @return <code>EliminationHeuristic</code>
     */
    private EliminationHeuristic heuristicFactory (ProbNet markovNetwork)
    {
        List<List<Variable>> variables;
        variables = new ArrayList<> ();
        variables.add (markovNetwork.getChanceAndDecisionVariables ());
        EliminationHeuristic heuristic;
        heuristic = new MinimalFillIn (markovNetwork, variables);
        return heuristic;
    }

	/**
	 * Creates an heuristic associated to <code>network</code>
	 *
	 * @param markovNetworkInference
	 *            <code>MarkovDecisionNetwork</code>
	 * @param queryVariables
	 * @param conditioningVariables
	 * @return <code>EliminationHeuristic</code>
	 */
	private EliminationHeuristic factoryHeuristic(ProbNet markovNetworkInference,
			List<Variable> queryVariables, List<Variable> evidenceVariables,
			List<Variable> conditioningVariables,  List<Variable> variablesToEliminate, PartialOrder partialOrder) {

		//Maybe this step is not necessary, because "pre & post" or "only post"?
        List<List<Variable>> projectedOrderVariables = null;

		projectedOrderVariables = partialOrder.projectPartialOrder(queryVariables, evidenceVariables, conditioningVariables, variablesToEliminate);

        return heuristicFactory.getHeuristic(markovNetworkInference, projectedOrderVariables);
	}

    public String toString ()
    {
        StringBuffer buffer = new StringBuffer (this.getClass ().getSimpleName () + "\n");
        buffer.append ("Storage level: " + storageLevel + "\n");
        /*
         * if (heuristic != null) { buffer.append("Elimination heuristic: " +
         * heuristic.getClass().getSimpleName() + ". "); } else {
         * buffer.append("No elimination heuristic. "); }
         */
        if (netCompiled)
        {
            buffer.append ("Net compiled.");
        }
        else
        {
            buffer.append ("Net not compiled.");
        }
        return buffer.toString ();
    }
    
	@Override
	public Potential getOptimizedPolicy(Variable decisionVariable)
			throws IncompatibleEvidenceException, UnexpectedInferenceException {
		// TODO Auto-generated method stub
		return null;
	}

	@Override
	public Potential getExpectedUtilities(Variable decisionVariable)
			throws IncompatibleEvidenceException, UnexpectedInferenceException {
		// TODO Auto-generated method stub
		return null;
	}   
	
	// To use when decisions appear in the network
	private void drawInformationalLinks(ProbNet probNet) {
		try {
			// Auxiliary variables to create the link
			Variable variable = null;
			Variable firstLinkVariable = null;
			// The informational links have to be drawn from the previous decision to the following one.
			// Thus, we need the variables ordered.
			PartialOrder partialOrder = new PartialOrder(probNet);

			// Once we have them, we can iterate over them to draw the links
			for (List<Variable> partialOrderList : partialOrder.getOrder()) {
				variable = partialOrderList.get(0);
				// If the first element of the list is a decision, we will see if we have to make a link
				if (probNet.getNode(variable).getNodeType() == NodeType.DECISION) {
					// If the first element of the new link is not set, the located variable will be it
					if (firstLinkVariable == null) {
						firstLinkVariable = variable;
					}
					else {
						// if a link does not exist
						if (probNet.getLink(probNet.getNode(firstLinkVariable), probNet.getNode(variable), true) == null) {
							// a new link has to be made 
							probNet.addLink(firstLinkVariable, variable, true);
						}
						// and the second variable of the link, will be first variable for the following link
						firstLinkVariable = variable;
					}
				}
			}
		} catch (WrongGraphStructureException | NodeNotFoundException e) {
			// TODO Auto-generated catch block
			e.printStackTrace();
		}

	}
	
}
