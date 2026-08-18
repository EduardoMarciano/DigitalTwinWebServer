package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author;

import br.com.eduardo.marciano.meneses.digital_twin_web_server.persistence.identifier.AssignedOrGeneratedIdentifier;
import jakarta.persistence.Cacheable;
import jakarta.persistence.Column;
import jakarta.persistence.Entity;
import jakarta.persistence.Id;
import jakarta.persistence.Table;
import lombok.AllArgsConstructor;
import lombok.Getter;
import lombok.NoArgsConstructor;
import lombok.Setter;
import org.hibernate.annotations.Cache;
import org.hibernate.annotations.CacheConcurrencyStrategy;
import org.hibernate.annotations.CreationTimestamp;
import org.hibernate.annotations.UpdateTimestamp;

import java.time.LocalDateTime;

@Entity
@Cacheable
@Table(name = "authors")
@Getter @Setter @NoArgsConstructor @AllArgsConstructor
@Cache(usage = CacheConcurrencyStrategy.READ_WRITE, region = "author")
public class Author {

	public Author(Long id) {
		this.id = id;
	}

    public Author(Long id, String name, String email) {
        this(id);
        this.name = name;
        this.email = email;
    }

    @Id
	@AssignedOrGeneratedIdentifier
	private Long id;

    @Column(nullable = false, unique = true)
    private String name;

    @Column(nullable = false, unique = true)
    private String email;

	@CreationTimestamp
	@Column(name = "created_at", nullable = false, updatable = false)
	private LocalDateTime createdAt;

	@UpdateTimestamp
	@Column(name = "updated_at", nullable = false)
	private LocalDateTime updatedAt;
}
